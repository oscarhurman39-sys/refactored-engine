"""
Tests for the insider + FinBERT sentiment backtest pipeline.

These lock in the correctness fixes that distinguish the hardened pipeline from
the original draft: no look-ahead, next-trading-day mapping of insider filings,
honest cost modeling, and trade counting. Everything here runs offline (no
network, no model download) — FinBERT is exercised through a stub.

Run: python -m pytest test_tsla_insider_sentiment_backtest.py -v
"""

from io import StringIO

import numpy as np
import pandas as pd
import pytest

import tsla_insider_sentiment_backtest as m


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture
def price():
    """Business-day price frame, Jan 2021, steadily rising."""
    idx = pd.bdate_range("2021-01-01", "2021-01-29")
    return pd.DataFrame({"Close": np.linspace(100.0, 120.0, len(idx))}, index=idx)


@pytest.fixture
def embedded_filings():
    df = pd.read_csv(StringIO(m.INSIDER_CSV), parse_dates=["filing_date"])
    df["transaction"] = df["transaction"].str.strip()
    return df


# --------------------------------------------------------------------------- #
# Insider signal
# --------------------------------------------------------------------------- #
def test_weekend_filing_maps_to_next_trading_day(price):
    # 2021-01-09 is a Saturday; next trading day is Monday 2021-01-11.
    filings = pd.DataFrame(
        {
            "filing_date": pd.to_datetime(["2021-01-09", "2021-01-09"]),
            "ticker": ["TSLA", "TSLA"],
            "insider": ["A", "B"],
            "transaction": ["P", "P"],
            "shares": [1, 1],
            "price": [1.0, 1.0],
            "value": [1, 1],
        }
    )
    sig = m.generate_insider_signal(filings, price, hold_days=3)
    entries = sig[sig == 1].index.tolist()
    assert entries[0] == pd.Timestamp("2021-01-11")
    assert len(entries) == 3  # hold_days respected


def test_filing_past_history_is_skipped(price):
    filings = pd.DataFrame(
        {
            "filing_date": pd.to_datetime(["2099-01-01", "2099-01-01"]),
            "ticker": ["TSLA", "TSLA"],
            "insider": ["A", "B"],
            "transaction": ["P", "P"],
            "shares": [1, 1],
            "price": [1.0, 1.0],
            "value": [1, 1],
        }
    )
    sig = m.generate_insider_signal(filings, price, hold_days=3)
    assert sig.sum() == 0  # nothing maps into the price window


def test_single_buyer_does_not_trigger_cluster(price):
    filings = pd.DataFrame(
        {
            "filing_date": pd.to_datetime(["2021-01-11"]),
            "ticker": ["TSLA"],
            "insider": ["A"],
            "transaction": ["P"],
            "shares": [1],
            "price": [1.0],
            "value": [1],
        }
    )
    sig = m.generate_insider_signal(filings, price, cluster_threshold=2, hold_days=3)
    assert sig.sum() == 0  # only one buyer < cluster_threshold


def test_embedded_csv_yields_expected_clusters():
    # Three days qualify: 2021-06-02, 2022-06-01, 2023-02-21 (>=2 distinct buyers).
    idx = pd.bdate_range("2021-01-01", "2024-01-01")
    price = pd.DataFrame({"Close": np.ones(len(idx))}, index=idx)
    df = pd.read_csv(StringIO(m.INSIDER_CSV), parse_dates=["filing_date"])
    df["transaction"] = df["transaction"].str.strip()
    sig = m.generate_insider_signal(df, price, hold_days=1)
    entries = [d.strftime("%Y-%m-%d") for d in sig[sig == 1].index]
    assert entries == ["2021-06-02", "2022-06-01", "2023-02-21"]


def test_empty_filings_returns_zero_signal(price):
    empty = pd.DataFrame(columns=["filing_date", "ticker", "insider", "transaction"])
    sig = m.generate_insider_signal(empty, price)
    assert sig.sum() == 0
    assert sig.index.equals(price.index)


# --------------------------------------------------------------------------- #
# Sentiment signal
# --------------------------------------------------------------------------- #
def test_sentiment_enters_on_spike_and_exits_on_weakness(price):
    sent = pd.DataFrame(
        {
            "date": price.index,
            "mentions": [1] * len(price),
            # Baseline 0.2: above the 0.1 exit floor (so a held position survives)
            # but below the 0.3 entry threshold (so no spurious entries).
            "sentiment": [0.2] * len(price),
        }
    )
    # Spike + strong positive sentiment on bar 5; collapse to weak on bar 8.
    sent.loc[5, "mentions"] = 50
    sent.loc[5, "sentiment"] = 0.9
    sent.loc[8, "sentiment"] = 0.0  # triggers exit (< 0.1)
    sig = m.generate_sentiment_signal(sent, price)
    assert sig.iloc[5] == 1
    assert sig.iloc[7] == 1  # holds while sentiment stays above the exit floor
    assert sig.iloc[8] == 0  # exits on weakness


# --------------------------------------------------------------------------- #
# Harness: no look-ahead, costs, trade counting
# --------------------------------------------------------------------------- #
def test_no_look_ahead_signal_is_lagged(price):
    h = m.MiniHarness(price, commission=0.0, slippage_bps=0.0)
    sig = pd.Series(0, index=price.index)
    sig.iloc[3] = 1  # signal known at close of bar 3
    res = h.run(sig)
    # Position is taken the *next* bar, not the same bar -> no look-ahead.
    assert res["Position"].iloc[3] == 0
    assert res["Position"].iloc[4] == 1
    assert res["Strat_Gross"].iloc[3] == 0.0


def test_costs_charged_on_position_change():
    idx = pd.bdate_range("2021-01-01", "2021-01-15")
    price = pd.DataFrame({"Close": [100.0] * len(idx)}, index=idx)  # flat -> isolate costs
    h = m.MiniHarness(price, commission=0.001, slippage_bps=5)  # 0.001 + 0.0005 = 0.0015
    sig = pd.Series(0, index=idx)
    sig.iloc[2:5] = 1
    res = h.run(sig)
    total_cost = res["Cost"].sum()
    # One entry + one exit, each charged 0.0015 of the round-trip change.
    assert total_cost == pytest.approx(2 * 0.0015, rel=1e-9)


def test_trade_count_is_round_trips(price):
    h = m.MiniHarness(price)
    sig = pd.Series(0, index=price.index)
    sig.iloc[1:3] = 1
    sig.iloc[6:8] = 1  # two distinct long stints
    met = h.metrics(h.run(sig))
    assert met["Trades"] == 2


def test_benchmark_matches_buy_and_hold(price):
    h = m.MiniHarness(price)
    res = h.run(pd.Series(0, index=price.index))
    bench = h.metrics(res, use_strat=False)
    expected = (price["Close"].iloc[-1] / price["Close"].iloc[0] - 1) * 100
    assert bench["TotalReturn%"] == pytest.approx(expected, rel=1e-6)
    assert bench["ExposurePct"] == pytest.approx(0.0)  # benchmark exposure col is position


# --------------------------------------------------------------------------- #
# Data loaders / FinBERT branch (offline)
# --------------------------------------------------------------------------- #
def test_offline_price_fallback_is_deterministic():
    a = m._synthetic_prices("2021-01-01", "2021-03-01", "TSLA")
    b = m._synthetic_prices("2021-01-01", "2021-03-01", "TSLA")
    assert not a.empty
    assert a["Close"].equals(b["Close"])  # deterministic per ticker


def test_synthetic_sentiment_is_deterministic():
    a = m.fetch_historical_sentiment("2021-01-01", "2021-02-01", "TSLA")
    b = m.fetch_historical_sentiment("2021-01-01", "2021-02-01", "TSLA")
    assert list(a["sentiment"]) == list(b["sentiment"])


def test_real_headlines_use_finbert(monkeypatch):
    # Stub FinBERT so no model download/network is needed.
    monkeypatch.setattr(m, "_FINBERT", lambda texts: [0.9 for _ in texts])
    sent = m.fetch_historical_sentiment(
        "2021-01-01",
        "2021-01-05",
        "TSLA",
        headlines={"2021-01-03": ["Tesla beats earnings", "Record deliveries"]},
    )
    row = sent.loc[sent["date"] == "2021-01-03"].iloc[0]
    assert row["mentions"] == 2
    assert row["sentiment"] == pytest.approx(0.9)


# --------------------------------------------------------------------------- #
# Monte-Carlo honesty baseline
# --------------------------------------------------------------------------- #
def test_random_percentile_in_range(price):
    h = m.MiniHarness(price)
    pct = m.random_signal_percentile(h, exposure_frac=0.3, observed_sharpe=0.0, n_trials=50)
    assert 0.0 <= pct <= 100.0


def test_random_percentile_none_for_zero_exposure(price):
    h = m.MiniHarness(price)
    assert m.random_signal_percentile(h, exposure_frac=0.0, observed_sharpe=1.0) is None


# --------------------------------------------------------------------------- #
# End-to-end smoke test (synthetic everything, no network)
# --------------------------------------------------------------------------- #
def test_pipeline_runs_offline():
    rc = m.main(["--no-mc", "--ticker", "TSLA", "--start", "2021-01-01", "--end", "2021-06-01"])
    assert rc == 0
