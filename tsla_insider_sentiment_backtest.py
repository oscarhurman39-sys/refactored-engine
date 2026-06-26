"""
INSIDER + FINBERT SENTIMENT — HONEST MULTI-SIGNAL BACKTEST
===========================================================
Runs two long-only signals on a ticker (default TSLA, 2021-2024), compares them
side-by-side against buy-and-hold, and stress-tests each against a random-signal
baseline so a "good-looking" result can't hide.

This is the hardened rewrite of the original master pipeline. The major changes
over the first draft are correctness and honesty, not features:

  * Insider cluster signal now maps each filing to the *next available trading
    day* (filings on weekends/holidays were silently dropped before) and holds
    the position for a configurable window instead of a 1-bar pulse.
  * Fixed the groupby aggregation that mixed a per-group Series with a full-frame
    boolean mask when counting unique buyers.
  * Transaction costs now include commission AND slippage (repo standard), not
    slippage only.
  * FinBERT is loaded lazily and only when real text is scored. The original
    downloaded a ~400 MB model at import time and then never used it.
  * The synthetic sentiment feed is loudly labelled as noise and benchmarked
    against a Monte-Carlo random-signal distribution, because trading on
    random data and reporting the return is exactly the lie this repo exists
    to catch.
  * Runs fully offline: if yfinance is missing or the download fails, it falls
    back to a deterministic synthetic price series so the pipeline still runs
    (clearly flagged as not real).

Status: research / education only. No live trading. See README.

Usage:
    python tsla_insider_sentiment_backtest.py
    python tsla_insider_sentiment_backtest.py --ticker TSLA --hold-days 10 --plot out.png
    python tsla_insider_sentiment_backtest.py --no-mc        # skip Monte-Carlo baseline
"""

from __future__ import annotations

import argparse
import logging
import sys
from io import StringIO
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("backtest")

TRADING_DAYS = 252


# ============================================================
# 1. INSIDER TRADES DATA (embedded sample; swap for a live SEC Form 4 loader)
# ============================================================
INSIDER_CSV = """
filing_date,ticker,insider,transaction,shares,price,value
2021-03-15,TSLA,Elon Musk,S,100000,700.00,70000000
2021-03-16,TSLA,Elon Musk,S,80000,695.00,55600000
2021-06-01,TSLA,Robyn Denholm,P,2000,625.00,1250000
2021-06-02,TSLA,Robyn Denholm,P,3000,630.00,1890000
2021-06-02,TSLA,Ira Ehrenpreis,P,1500,630.00,945000
2021-12-15,TSLA,Elon Musk,S,150000,1050.00,157500000
2022-02-25,TSLA,Robyn Denholm,P,2500,850.00,2125000
2022-06-01,TSLA,Zachary Kirkhorn,P,3000,700.00,2100000
2022-06-01,TSLA,Ira Ehrenpreis,P,1000,700.00,700000
2023-02-20,TSLA,Robyn Denholm,P,5000,200.00,1000000
2023-02-21,TSLA,Zachary Kirkhorn,P,2000,205.00,410000
2023-02-21,TSLA,Ira Ehrenpreis,P,1500,205.00,307500
2023-06-01,TSLA,Elon Musk,P,5000,250.00,1250000
2023-06-02,TSLA,Robyn Denholm,P,3000,255.00,765000
"""


# ============================================================
# 2. PRICE DATA (live with a deterministic offline fallback)
# ============================================================
def load_price_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Return a DataFrame indexed by trading day with a single 'Close' column.

    Tries yfinance first. If yfinance is unavailable or the request fails/empty,
    falls back to a deterministic synthetic geometric-Brownian-motion series so
    the rest of the pipeline can still run. The fallback is clearly flagged and
    must never be mistaken for real prices.
    """
    try:
        import yfinance as yf

        log.info("Downloading %s price data (%s to %s)...", ticker, start, end)
        raw = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
        if raw is not None and not raw.empty:
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.droplevel(1)
            price = raw[["Close"]].copy()
            price["Close"] = price["Close"].ffill()
            price = price.dropna()
            if not price.empty:
                return price
        log.warning("yfinance returned no data for %s; using synthetic fallback.", ticker)
    except Exception as exc:  # ImportError, network errors, schema changes, etc.
        log.warning("Price download failed (%s); using synthetic fallback.", exc)

    return _synthetic_prices(start, end, ticker)


def _synthetic_prices(start: str, end: str, ticker: str) -> pd.DataFrame:
    """Deterministic synthetic daily close series (business days). NOT REAL DATA."""
    dates = pd.bdate_range(start, end)
    seed = abs(hash(ticker)) % (2**32)
    rng = np.random.default_rng(seed)
    daily_ret = rng.normal(0.0005, 0.03, len(dates))  # ~13%/yr drift, 48%/yr vol
    close = 200.0 * np.exp(np.cumsum(daily_ret))
    log.warning("*** Using SYNTHETIC prices for %s — results are illustrative only. ***", ticker)
    return pd.DataFrame({"Close": close}, index=dates)


# ============================================================
# 3. FINBERT SENTIMENT SCORER (lazy; only loaded when real text is scored)
# ============================================================
_FINBERT: Optional[Callable] = None


def get_finbert_scorer() -> Optional[Callable[[Sequence[str]], List[float]]]:
    """Return a function mapping a list of texts -> sentiment scores in [-1, 1].

    Returns None if transformers/torch aren't installed. The model is loaded once
    on first call (not at import) so a default synthetic run never touches it.
    """
    global _FINBERT
    if _FINBERT is not None:
        return _FINBERT
    try:
        from transformers import pipeline
    except Exception as exc:
        log.warning("FinBERT unavailable (%s). Real-text scoring disabled.", exc)
        return None

    log.info("Loading FinBERT (ProsusAI/finbert)...")
    clf = pipeline("sentiment-analysis", model="ProsusAI/finbert", device=-1)

    def score(texts: Sequence[str]) -> List[float]:
        out = []
        for res in clf(list(texts), truncation=True):
            label, prob = res["label"].lower(), res["score"]
            out.append(prob if label == "positive" else -prob if label == "negative" else 0.0)
        return out

    _FINBERT = score
    return _FINBERT


# ============================================================
# 4. SENTIMENT FEED (synthetic by default; can score real headlines via FinBERT)
# ============================================================
def fetch_historical_sentiment(
    start: str,
    end: str,
    ticker: str,
    headlines: Optional[Dict[str, List[str]]] = None,
) -> pd.DataFrame:
    """Daily sentiment frame with columns: date, mentions, sentiment.

    If `headlines` (a {date_str: [texts]} mapping) is provided and FinBERT is
    available, real scores are computed. Otherwise a deterministic synthetic
    noise feed is returned — clearly NOT a tradeable signal, kept only so the
    pipeline is runnable end-to-end.
    """
    dates = pd.date_range(start, end, freq="D")

    if headlines:
        scorer = get_finbert_scorer()
        if scorer is not None:
            mentions, sentiment = [], []
            for d in dates:
                texts = headlines.get(d.strftime("%Y-%m-%d"), [])
                scores = scorer(texts) if texts else []
                mentions.append(len(texts))
                sentiment.append(float(np.mean(scores)) if scores else 0.0)
            return pd.DataFrame({"date": dates, "mentions": mentions, "sentiment": sentiment})

    log.warning("*** Using SYNTHETIC sentiment (random noise) — not investable. ***")
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "date": dates,
            "mentions": rng.poisson(2, len(dates)),
            "sentiment": rng.normal(0.15, 0.30, len(dates)).clip(-1, 1),
        }
    )


# ============================================================
# 5. SIGNAL GENERATORS
# ============================================================
def _next_trading_day(target: pd.Timestamp, index: pd.DatetimeIndex) -> Optional[pd.Timestamp]:
    """First trading day on/after `target`, or None if past the end of `index`."""
    pos = index.searchsorted(target)
    return index[pos] if pos < len(index) else None


def generate_insider_signal(
    filings_df: pd.DataFrame,
    price_df: pd.DataFrame,
    ticker: str = "TSLA",
    cluster_threshold: int = 2,
    buy_ratio_threshold: float = 1.5,
    hold_days: int = 10,
) -> pd.Series:
    """Long signal when >= `cluster_threshold` distinct insiders buy on the same
    day with a buy/sell ratio >= `buy_ratio_threshold`. Each cluster enters on the
    next trading day and is held for `hold_days` bars.
    """
    signal = pd.Series(0, index=price_df.index, dtype=int)
    if filings_df.empty:
        return signal

    df = filings_df[filings_df["ticker"] == ticker].copy()
    if df.empty:
        return signal

    daily = df.groupby("filing_date").apply(
        lambda g: pd.Series(
            {
                "unique_buyers": g.loc[g["transaction"] == "P", "insider"].nunique(),
                "total_buys": (g["transaction"] == "P").sum(),
                "total_sells": (g["transaction"] == "S").sum(),
            }
        ),
        include_groups=False,
    )
    daily["buy_sell_ratio"] = daily["total_buys"] / daily["total_sells"].replace(0, 1)
    qualifying = daily[
        (daily["unique_buyers"] >= cluster_threshold)
        & (daily["buy_sell_ratio"] >= buy_ratio_threshold)
    ].index

    index = price_df.index
    for filing_date in qualifying:
        entry = _next_trading_day(pd.Timestamp(filing_date), index)
        if entry is None:
            log.warning("Insider cluster on %s falls past price history; skipped.", filing_date)
            continue
        start = index.get_loc(entry)
        signal.iloc[start : start + hold_days] = 1

    return signal


def generate_sentiment_signal(
    sent_df: pd.DataFrame,
    price_df: pd.DataFrame,
    mention_threshold: float = 2.0,
    sentiment_threshold: float = 0.3,
) -> pd.Series:
    """Long when daily mentions spike above `mention_threshold`x their 5-day
    average AND sentiment > `sentiment_threshold`. Exit on weak/zero sentiment.
    """
    signal = pd.Series(0, index=price_df.index, dtype=int)
    if sent_df.empty:
        return signal

    sent = sent_df.set_index("date").reindex(price_df.index).fillna(0.0)
    sent["mentions_avg"] = sent["mentions"].rolling(5, min_periods=1).mean()
    entry = (sent["mentions"] > mention_threshold * sent["mentions_avg"]) & (
        sent["sentiment"] > sentiment_threshold
    )
    exit_cond = (sent["sentiment"] < 0.1) | (sent["mentions"] == 0)

    in_pos = False
    for i in range(1, len(signal)):
        if not in_pos and entry.iloc[i]:
            in_pos = True
        elif in_pos and exit_cond.iloc[i]:
            in_pos = False
        signal.iloc[i] = int(in_pos)
    return signal


# ============================================================
# 6. BACKTEST HARNESS (long-only, commission + slippage, 1-bar lag)
# ============================================================
class MiniHarness:
    def __init__(
        self,
        price_df: pd.DataFrame,
        initial: float = 100_000,
        slippage_bps: float = 5,
        commission: float = 0.001,
        risk_free_rate: float = 0.0,
    ):
        self.price = price_df
        self.initial = initial
        self.slippage = slippage_bps / 10_000.0
        self.commission = commission
        self.rf_daily = risk_free_rate / TRADING_DAYS

    def run(self, signal: pd.Series) -> pd.DataFrame:
        df = self.price.copy()
        # 1-bar lag is the no-look-ahead defense: act on yesterday's signal today.
        df["Position"] = signal.shift(1).fillna(0).clip(0, 1)
        df["Asset_Ret"] = df["Close"].pct_change().fillna(0)
        df["Strat_Gross"] = df["Position"] * df["Asset_Ret"]

        pos_change = df["Position"].diff().abs().fillna(0)
        df["Cost"] = pos_change * (self.slippage + self.commission)
        df["Strat_Net"] = df["Strat_Gross"] - df["Cost"]

        df["Bench_Equity"] = self.initial * (1 + df["Asset_Ret"]).cumprod()
        df["Strat_Equity"] = self.initial * (1 + df["Strat_Net"]).cumprod()
        return df

    def metrics(self, df: pd.DataFrame, use_strat: bool = True) -> Dict[str, float]:
        eq_col = "Strat_Equity" if use_strat else "Bench_Equity"
        ret_col = "Strat_Net" if use_strat else "Asset_Ret"
        eq, ret = df[eq_col], df[ret_col].dropna()

        final = eq.iloc[-1]
        total_ret = (final / self.initial - 1) * 100
        years = len(df) / TRADING_DAYS
        cagr = ((final / self.initial) ** (1 / years) - 1) * 100 if final > 0 and years > 0 else -100.0

        excess = ret - self.rf_daily
        sharpe = (excess.mean() / ret.std()) * np.sqrt(TRADING_DAYS) if ret.std() != 0 else 0.0
        max_dd = ((eq / eq.cummax()) - 1).min() * 100
        # Round-trips: a 0->1 entry is one trade.
        entries = int(((df["Position"] == 1) & (df["Position"].shift(1) == 0)).sum())

        return {
            "TotalReturn%": total_ret,
            "CAGR%": cagr,
            "Sharpe": sharpe,
            "MaxDD%": max_dd,
            "Trades": entries,
            "ExposurePct": df["Position"].mean() * 100,
        }


# ============================================================
# 7. HONESTY CHECK — random-signal Monte-Carlo baseline
# ============================================================
def random_signal_percentile(
    harness: MiniHarness,
    exposure_frac: float,
    observed_sharpe: float,
    n_trials: int = 300,
    seed: int = 0,
) -> Optional[float]:
    """Percentile of `observed_sharpe` within Sharpes of random long signals that
    hold the market the same fraction of the time. ~50 means "indistinguishable
    from luck"; >95 is the bar a real edge must clear.
    """
    n = len(harness.price)
    if n == 0 or exposure_frac <= 0:
        return None
    rng = np.random.default_rng(seed)
    sharpes = np.empty(n_trials)
    for t in range(n_trials):
        rand_sig = pd.Series((rng.random(n) < exposure_frac).astype(int), index=harness.price.index)
        sharpes[t] = harness.metrics(harness.run(rand_sig))["Sharpe"]
    return float((sharpes < observed_sharpe).mean() * 100)


# ============================================================
# 8. REPORTING
# ============================================================
def print_comparison(
    insider: Dict[str, float],
    sentiment: Dict[str, float],
    bench: Dict[str, float],
    ticker: str,
    start: str,
    end: str,
) -> None:
    print("\n" + "=" * 70)
    print(f"   MULTI-SIGNAL BACKTEST COMPARISON ({ticker} {start[:4]}-{end[:4]})")
    print("=" * 70)
    print(f"{'Metric':<15}{'Insider':>12}{'Sentiment':>12}{'Buy&Hold':>12}")
    print("-" * 70)
    for k in ["TotalReturn%", "CAGR%", "Sharpe", "MaxDD%"]:
        print(f"{k:<15}{insider[k]:>12.2f}{sentiment[k]:>12.2f}{bench[k]:>12.2f}")
    print(f"{'Trades':<15}{insider['Trades']:>12d}{sentiment['Trades']:>12d}{'-':>12}")
    print(f"{'Exposure%':<15}{insider['ExposurePct']:>12.1f}{sentiment['ExposurePct']:>12.1f}{100.0:>12.1f}")
    print("=" * 70)


def print_honesty_notes(
    insider: Dict[str, float],
    sentiment: Dict[str, float],
    insider_pct: Optional[float],
    sentiment_pct: Optional[float],
    synthetic_sentiment: bool,
) -> None:
    print("\nHONESTY CHECK")
    print("-" * 70)
    if insider["Trades"] < 5:
        print(f"* Insider edge rests on only {insider['Trades']} trades — that is noise, not signal.")
    if insider_pct is not None:
        print(f"* Insider Sharpe beats {insider_pct:.0f}% of random signals (need >95% to be interesting).")
    if sentiment_pct is not None:
        print(f"* Sentiment Sharpe beats {sentiment_pct:.0f}% of random signals.")
    if synthetic_sentiment:
        print("* Sentiment feed is SYNTHETIC NOISE: its returns are not investable and are")
        print("  shown only to demonstrate the harness. Wire fetch_historical_sentiment to")
        print("  real headlines + FinBERT before drawing any conclusion.")
    print("-" * 70)


def plot_equity(insider_df: pd.DataFrame, sentiment_df: pd.DataFrame, ticker: str, path: Optional[str], show: bool) -> None:
    try:
        import matplotlib

        if not show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        log.warning("matplotlib unavailable (%s); skipping plot.", exc)
        return

    plt.figure(figsize=(12, 6))
    plt.plot(insider_df.index, insider_df["Strat_Equity"], label="Insider Strategy", color="blue")
    plt.plot(sentiment_df.index, sentiment_df["Strat_Equity"], label="Sentiment Strategy (synthetic)", color="green")
    plt.plot(insider_df.index, insider_df["Bench_Equity"], label=f"{ticker} Buy & Hold", color="gray", alpha=0.7)
    plt.title(f"Insider vs FinBERT Sentiment vs {ticker} Buy & Hold")
    plt.ylabel("Equity ($)")
    plt.legend()
    plt.grid(alpha=0.3)
    if path:
        plt.savefig(path, dpi=120, bbox_inches="tight")
        log.info("Saved equity-curve plot to %s", path)
    if show:
        plt.show()
    plt.close()


# ============================================================
# 9. MAIN
# ============================================================
def run_pipeline(args: argparse.Namespace) -> int:
    price_df = load_price_data(args.ticker, args.start, args.end)
    if price_df.empty:
        log.error("No price data available; aborting.")
        return 1

    log.info("Loading insider trades...")
    insider_df = pd.read_csv(StringIO(INSIDER_CSV), parse_dates=["filing_date"])
    insider_df["transaction"] = insider_df["transaction"].str.strip()
    insider_signal = generate_insider_signal(insider_df, price_df, ticker=args.ticker, hold_days=args.hold_days)

    log.info("Loading sentiment feed...")
    sent_df = fetch_historical_sentiment(args.start, args.end, args.ticker)
    synthetic_sentiment = True  # default feed is synthetic; flips when real headlines are wired in
    sent_signal = generate_sentiment_signal(sent_df, price_df)

    harness = MiniHarness(
        price_df,
        initial=args.capital,
        slippage_bps=args.slippage_bps,
        commission=args.commission,
        risk_free_rate=args.risk_free,
    )
    insider_res = harness.run(insider_signal)
    sentiment_res = harness.run(sent_signal)

    insider_m = harness.metrics(insider_res, use_strat=True)
    sentiment_m = harness.metrics(sentiment_res, use_strat=True)
    bench_m = harness.metrics(insider_res, use_strat=False)

    print_comparison(insider_m, sentiment_m, bench_m, args.ticker, args.start, args.end)

    insider_pct = sentiment_pct = None
    if not args.no_mc:
        log.info("Running random-signal Monte-Carlo baseline (%d trials each)...", args.mc_trials)
        insider_pct = random_signal_percentile(
            harness, insider_m["ExposurePct"] / 100, insider_m["Sharpe"], n_trials=args.mc_trials
        )
        sentiment_pct = random_signal_percentile(
            harness, sentiment_m["ExposurePct"] / 100, sentiment_m["Sharpe"], n_trials=args.mc_trials, seed=1
        )

    print_honesty_notes(insider_m, sentiment_m, insider_pct, sentiment_pct, synthetic_sentiment)

    if args.plot is not None or args.show:
        plot_equity(insider_res, sentiment_res, args.ticker, args.plot, args.show)

    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Insider + FinBERT sentiment honest backtest.")
    p.add_argument("--ticker", default="TSLA")
    p.add_argument("--start", default="2021-01-01")
    p.add_argument("--end", default="2024-01-01")
    p.add_argument("--capital", type=float, default=100_000)
    p.add_argument("--slippage-bps", type=float, default=5.0)
    p.add_argument("--commission", type=float, default=0.001, help="fraction per trade, e.g. 0.001 = 0.1%%")
    p.add_argument("--risk-free", type=float, default=0.0, help="annual risk-free rate, e.g. 0.04")
    p.add_argument("--hold-days", type=int, default=10, help="bars to hold after an insider cluster buy")
    p.add_argument("--mc-trials", type=int, default=300)
    p.add_argument("--no-mc", action="store_true", help="skip the random-signal Monte-Carlo baseline")
    p.add_argument("--plot", nargs="?", const="equity_curves.png", default=None, help="save equity plot to PATH")
    p.add_argument("--show", action="store_true", help="display the plot interactively")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    return run_pipeline(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
