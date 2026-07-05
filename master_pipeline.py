"""
master_pipeline.py — Insider + FinBERT-Sentiment multi-signal honest backtest.

RESEARCH / EDUCATION ONLY.  Paper signals, no order execution, live_mode never set.

Pipeline
--------
    prices   ── yfinance (TSLA), synthetic GBM fallback when offline
    insider  ── integrations.openinsider  (OpenInsider HTTP/Playwright → embedded)
    sentiment── integrations.social_sentiment (CSV/Reddit + FinBERT → synthetic)
        │
        ├── insider cluster-buy signal      (≥N distinct buyers, buy/sell ratio gate)
        ├── sentiment spike signal          (mention spike + bullish FinBERT score)
        └── combined signal                 (AND-agreement  |  insider+confirm filter)
        │
    MiniHarness ── shift(1) anti-look-ahead · slippage · exact compounding
        │
    side-by-side metrics table + equity-curve plot (saved to PNG)

Honesty guards (kept intact — do not weaken):
    • signals shifted 1 bar before they affect P&L (no look-ahead)
    • per-trade slippage charged on every position change
    • benchmark = the same asset's buy & hold, same costs
    • data provenance (LIVE vs OFFLINE/SYNTHETIC) printed every run

Usage
-----
    python master_pipeline.py
    python master_pipeline.py --ticker TSLA --combine-mode confirm --no-live
    python master_pipeline.py --sentiment-source csv --sentiment-csv data/tsla_posts.csv
"""
from __future__ import annotations

import argparse
import logging
import warnings

import matplotlib
matplotlib.use("Agg")  # headless — save figures, never block on a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from integrations.openinsider import load_insider_data
from integrations.social_sentiment import fetch_sentiment_data

warnings.filterwarnings("ignore")
log = logging.getLogger("master_pipeline")


# ============================================================================
# 1. PRICES — yfinance with a clearly-labelled synthetic fallback
# ============================================================================
def load_prices(ticker: str, start: str, end: str, *, prefer_live: bool = True,
                seed: int = 7) -> tuple[pd.DataFrame, str]:
    """Return (DataFrame[Close], source_label).  Never raises on network errors."""
    if prefer_live:
        try:
            import yfinance as yf
            raw = yf.download(ticker, start=start, end=end, progress=False)
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.droplevel(1)
            if not raw.empty and "Close" in raw.columns:
                return raw[["Close"]].copy(), "yfinance-live"
            log.warning("yfinance returned no data for %s — synthetic fallback", ticker)
        except Exception as exc:  # noqa: BLE001
            log.warning("yfinance unavailable (%s) — synthetic fallback", exc)

    # Synthetic geometric Brownian motion — deterministic, clearly NOT real prices.
    idx = pd.bdate_range(start, end)
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0005, 0.035, len(idx))   # TSLA-ish daily vol
    close = 250.0 * np.exp(np.cumsum(rets))
    return pd.DataFrame({"Close": close}, index=idx), "synthetic-offline"


# ============================================================================
# 2. SIGNAL GENERATORS
# ============================================================================
def generate_insider_signal(
    filings_df: pd.DataFrame,
    price_df: pd.DataFrame,
    *,
    ticker: str = "TSLA",
    cluster_threshold: int = 2,
    buy_ratio_threshold: float = 1.5,
    hold_days: int = 21,
) -> pd.Series:
    """
    Long after a cluster buy: ≥ cluster_threshold DISTINCT insiders purchase on a
    day AND buy/sell count ratio ≥ buy_ratio_threshold.  The position is held for
    ``hold_days`` trading days.

    A filing date is mapped to the first trading day on/after it; combined with
    the harness's 1-bar shift, entry happens the bar AFTER the signal — no
    look-ahead.
    """
    flat = pd.Series(0, index=price_df.index, dtype=int)
    if filings_df is None or filings_df.empty:
        return flat

    df = filings_df[filings_df["ticker"] == ticker].copy()
    if df.empty:
        return flat
    df["filing_date"] = pd.to_datetime(df["filing_date"]).dt.normalize()

    # Per-day aggregation — buggy-lambda-free: count distinct buyers from the
    # purchase subset, then buy/sell counts from the full day.
    buys = df[df["transaction"] == "P"]
    unique_buyers = buys.groupby("filing_date")["insider"].nunique()
    total_buys = df[df["transaction"] == "P"].groupby("filing_date").size()
    total_sells = df[df["transaction"] == "S"].groupby("filing_date").size()

    daily = pd.DataFrame({
        "unique_buyers": unique_buyers,
        "total_buys": total_buys,
        "total_sells": total_sells,
    }).fillna(0)
    # Pure-buy days (zero sells) are maximally bullish → ratio = +inf.
    daily["buy_sell_ratio"] = np.where(
        daily["total_sells"] > 0,
        daily["total_buys"] / daily["total_sells"],
        np.inf,
    )

    cond = (daily["unique_buyers"] >= cluster_threshold) & \
           (daily["buy_sell_ratio"] >= buy_ratio_threshold)
    trigger_dates = daily.index[cond]

    # Map each trigger to the first trading day >= the filing date, hold N bars.
    sig = flat.copy()
    n = len(sig)
    for dt in trigger_dates:
        pos = price_df.index.searchsorted(dt, side="left")
        if pos >= n:
            continue
        sig.iloc[pos:min(pos + hold_days, n)] = 1
    return sig


def generate_sentiment_signal(
    sent_df: pd.DataFrame,
    price_df: pd.DataFrame,
    *,
    mention_threshold: float = 2.0,
    sentiment_threshold: float = 0.3,
) -> tuple[pd.Series, pd.Series]:
    """
    Long when daily mentions spike above ``mention_threshold`` × the 5-day rolling
    average AND average sentiment > ``sentiment_threshold``.  Exit when sentiment
    drops below 0.1 or mentions hit zero.

    Returns (signal, aligned_daily_sentiment) — the latter feeds the combined
    "confirmation filter" mode.
    """
    flat = pd.Series(0, index=price_df.index, dtype=int)
    if sent_df is None or sent_df.empty:
        return flat, pd.Series(np.nan, index=price_df.index)

    # Roll non-trading dates (weekends/holidays) forward to the next trading
    # day so weekend chatter lands on Monday instead of being dropped.
    raw = sent_df.copy()
    pos = price_df.index.searchsorted(pd.DatetimeIndex(raw["date"]), side="left")
    keep = pos < len(price_df.index)
    raw = raw.loc[keep]
    raw["_w"] = raw["sentiment"] * raw["mentions"]
    raw["date"] = price_df.index[pos[keep]]
    agg = raw.groupby("date").agg(mentions=("mentions", "sum"), _w=("_w", "sum"))
    agg["sentiment"] = np.where(agg["mentions"] > 0, agg["_w"] / agg["mentions"], 0.0)

    sent = agg.reindex(price_df.index)
    aligned_sent = sent["sentiment"].copy()          # NaN = no data that day
    sent = sent.fillna({"mentions": 0, "sentiment": 0.0})
    # Spike is measured against the PREVIOUS 5 days' average (shifted so the
    # current day's own count can't inflate its baseline).
    sent["mentions_avg"] = sent["mentions"].rolling(5, min_periods=1).mean().shift(1)

    entry = (sent["mentions"] > mention_threshold * sent["mentions_avg"]) & \
            (sent["sentiment"] > sentiment_threshold)
    exit_cond = (sent["sentiment"] < 0.1) | (sent["mentions"] == 0)

    sig = flat.copy()
    in_pos = False
    e = entry.to_numpy()
    x = exit_cond.to_numpy()
    for i in range(1, len(sig)):
        if not in_pos and e[i]:
            in_pos = True
        elif in_pos and x[i]:
            in_pos = False
        sig.iloc[i] = 1 if in_pos else 0
    return sig, aligned_sent


def generate_combined_signal(
    insider_sig: pd.Series,
    sentiment_sig: pd.Series,
    *,
    mode: str = "and",
    daily_sentiment: pd.Series | None = None,
    confirm_floor: float = 0.0,
) -> pd.Series:
    """
    Combine insider and sentiment into one signal.

    mode="and"     → long ONLY when BOTH agree (insider==1 AND sentiment==1).
                     Highest conviction, fewest trades.
    mode="confirm" → long on the insider signal, but ONLY while sentiment is not
                     bearish (daily_sentiment >= confirm_floor).  Sentiment acts
                     as a veto/confirmation filter on the insider edge.  Days
                     with NO sentiment reading (NaN) do NOT confirm — a missing
                     data point is not evidence of neutral sentiment.
    """
    insider_sig, sentiment_sig = insider_sig.align(sentiment_sig, join="outer", fill_value=0)
    if mode == "and":
        return ((insider_sig == 1) & (sentiment_sig == 1)).astype(int)
    if mode == "confirm":
        if daily_sentiment is None:
            raise ValueError("mode='confirm' requires daily_sentiment")
        ds = daily_sentiment.reindex(insider_sig.index)
        # NaN >= floor evaluates False, so missing-data days veto the trade.
        return ((insider_sig == 1) & (ds >= confirm_floor)).astype(int)
    raise ValueError(f"unknown combine mode: {mode!r}")


# ============================================================================
# 3. BACKTEST HARNESS  (honesty guards intact)
# ============================================================================
class MiniHarness:
    """Shift signal 1 bar (no look-ahead) · per-trade slippage · exact compounding."""

    def __init__(self, price_df: pd.DataFrame, initial: float = 100_000.0,
                 slippage_bps: float = 5.0):
        self.price = price_df
        self.initial = initial
        self.slippage = slippage_bps / 10_000.0

    def run(self, signal: pd.Series) -> pd.DataFrame:
        df = self.price.copy()
        sig = signal.reindex(df.index).fillna(0)
        df["Position"] = sig.shift(1).fillna(0).clip(0, 1)        # ← anti look-ahead
        df["Asset_Ret"] = df["Close"].pct_change().fillna(0.0)
        df["Strat_Gross"] = df["Position"] * df["Asset_Ret"]
        pos_change = df["Position"].diff().abs().fillna(0)
        # Charge the closing exit if still in position on the final bar —
        # otherwise a signal that ends long gets its last exit for free.
        if len(df) and df["Position"].iloc[-1] > 0:
            pos_change.iloc[-1] += df["Position"].iloc[-1]
        df["Slippage"] = pos_change * self.slippage               # ← cost on turnover
        df["Strat_Net"] = df["Strat_Gross"] - df["Slippage"]
        df["Bench_Equity"] = self.initial * (1 + df["Asset_Ret"]).cumprod()
        df["Strat_Equity"] = self.initial * (1 + df["Strat_Net"]).cumprod()
        return df

    def metrics(self, df: pd.DataFrame, use_strat: bool = True) -> dict:
        eq = "Strat_Equity" if use_strat else "Bench_Equity"
        ret = "Strat_Net" if use_strat else "Asset_Ret"
        final = df[eq].iloc[-1]
        total_ret = (final / self.initial - 1) * 100
        years = len(df) / 252
        cagr = ((final / self.initial) ** (1 / years) - 1) * 100 if final > 0 and years > 0 else -100.0
        daily = df[ret].dropna()
        sharpe = (daily.mean() / daily.std()) * np.sqrt(252) if daily.std() != 0 else 0.0
        dd = ((df[eq] / df[eq].cummax()) - 1).min() * 100
        # Round trips: each 0→1 transition is one entry (position is 0/1).
        trades = int((df["Position"].diff() > 0).sum()) if use_strat else 0
        exposure = (df["Position"] > 0).mean() * 100 if use_strat else 100.0
        return {
            "TotalReturn%": total_ret,
            "CAGR%": cagr,
            "Sharpe": sharpe,
            "MaxDD%": dd,
            "Exposure%": exposure,
            "Trades": trades,
        }


# ============================================================================
# 4. REPORTING
# ============================================================================
def print_provenance(price_src, insider, sentiment) -> None:
    print("\n" + "─" * 72)
    print("DATA PROVENANCE  (honesty: know what you are actually testing)")
    print("─" * 72)
    print(f"  Prices    : {price_src}")
    print(f"  Insider   : {insider.source}  (live={insider.live}, rows={len(insider.df)})")
    print(f"  Sentiment : {sentiment.source}  (scorer={sentiment.scorer}, "
          f"live={sentiment.live}, point_in_time={sentiment.point_in_time})")
    for n in sentiment.notes:
        print(f"              · {n}")
    if not sentiment.point_in_time and sentiment.live:
        print("  ⚠ Sentiment is a LIVE scrape — valid for forward signals, NOT this "
              "historical backtest (look-ahead/survivorship).")
    if "synthetic" in price_src or insider.source == "embedded-fallback" \
            or sentiment.source == "synthetic":
        print("  ⚠ One or more inputs are OFFLINE/SYNTHETIC — numbers below are a "
              "plumbing demo, not evidence of edge.")


def print_comparison(metrics: dict[str, dict]) -> None:
    cols = list(metrics.keys())
    print("\n" + "=" * 72)
    print("        MULTI-SIGNAL BACKTEST COMPARISON")
    print("=" * 72)
    header = f"{'Metric':<14}" + "".join(f"{c:>14}" for c in cols)
    print(header)
    print("-" * len(header))
    for k in ["TotalReturn%", "CAGR%", "Sharpe", "MaxDD%", "Exposure%", "Trades"]:
        fmt = "{:>14.0f}" if k == "Trades" else "{:>14.2f}"
        row = f"{k:<14}" + "".join(fmt.format(metrics[c][k]) for c in cols)
        print(row)
    print("=" * 72)


def plot_equity(results: dict[str, pd.DataFrame], bench_df: pd.DataFrame,
                title: str, out_path: str) -> None:
    plt.figure(figsize=(12, 6))
    colors = {"Insider": "#2563eb", "Sentiment": "#16a34a", "Combined": "#7c3aed"}
    for name, df in results.items():
        plt.plot(df.index, df["Strat_Equity"], label=name,
                 color=colors.get(name), linewidth=1.8)
    plt.plot(bench_df.index, bench_df["Bench_Equity"], label="Buy & Hold",
             color="#9ca3af", alpha=0.8, linewidth=1.4)
    plt.title(title)
    plt.ylabel("Equity ($)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=110)
    plt.close()
    print(f"\n📈 Equity curve saved → {out_path}")


# ============================================================================
# 5. ORCHESTRATION
# ============================================================================
def run_pipeline(args) -> None:
    print(f"\n📈 Loading {args.ticker} prices ({args.start} → {args.end}) …")
    price_df, price_src = load_prices(args.ticker, args.start, args.end,
                                      prefer_live=not args.no_live)

    print("📄 Loading insider filings …")
    insider = load_insider_data(args.ticker, prefer_live=not args.no_live,
                                use_playwright=args.insider_playwright)

    print("📊 Loading social sentiment …")
    sentiment = fetch_sentiment_data(
        args.start, args.end, args.ticker,
        source="synthetic" if args.no_live else args.sentiment_source,
        csv_path=args.sentiment_csv,
    )

    # ── Signals ──────────────────────────────────────────────────────────────
    insider_sig = generate_insider_signal(insider.df, price_df, ticker=args.ticker)
    sentiment_sig, daily_sent = generate_sentiment_signal(sentiment.df, price_df)
    combined_sig = generate_combined_signal(
        insider_sig, sentiment_sig,
        mode=args.combine_mode, daily_sentiment=daily_sent,
    )

    # ── Backtests ────────────────────────────────────────────────────────────
    harness = MiniHarness(price_df)
    results = {
        "Insider": harness.run(insider_sig),
        "Sentiment": harness.run(sentiment_sig),
        "Combined": harness.run(combined_sig),
    }
    metrics = {name: harness.metrics(df, use_strat=True) for name, df in results.items()}
    bench_df = results["Insider"]  # benchmark column identical across runs
    metrics["Buy&Hold"] = harness.metrics(bench_df, use_strat=False)

    # ── Report ───────────────────────────────────────────────────────────────
    print_provenance(price_src, insider, sentiment)
    print(f"\nCombine mode: {args.combine_mode}  "
          f"(insider-only days={int((insider_sig>0).sum())}, "
          f"sentiment-only days={int((sentiment_sig>0).sum())}, "
          f"combined days={int((combined_sig>0).sum())})")
    print_comparison(metrics)
    plot_equity(results, bench_df,
                title=f"{args.ticker}: Insider vs Sentiment vs Combined ({args.combine_mode})",
                out_path=args.out)

    if any(t in price_src for t in ("synthetic",)) or sentiment.source == "synthetic":
        print("\nℹ Live data was blocked/unavailable, so this run used offline "
              "fallbacks. Re-run with network + `pip install -r requirements-research.txt` "
              "(and optionally transformers+torch for FinBERT) for a real evaluation.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Insider + Sentiment honest backtest pipeline")
    p.add_argument("--ticker", default="TSLA")
    p.add_argument("--start", default="2021-01-01")
    p.add_argument("--end", default="2024-01-01")
    p.add_argument("--combine-mode", default="and", choices=["and", "confirm"])
    p.add_argument("--sentiment-source", default="auto", choices=["auto", "csv", "reddit", "synthetic"])
    p.add_argument("--sentiment-csv", default=None, help="point-in-time posts CSV (date,text)")
    p.add_argument("--insider-playwright", action="store_true", help="use the Playwright scraper path")
    p.add_argument("--no-live", action="store_true", help="force offline fallbacks (no network)")
    p.add_argument("--out", default="master_pipeline_equity.png")
    p.add_argument("--verbose", "-v", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s — %(message)s")
    run_pipeline(args)


if __name__ == "__main__":
    main()
