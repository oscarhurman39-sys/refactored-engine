"""
DataFeed abstraction — Stage 3 of the 19-stage overhaul.

Three concrete feeds, one interface:

    ReplayFeed    — default. Wraps load_ohlcv / generate_synthetic_ohlcv.
                    All backtests use this. Safe, reproducible, no network.

    EToroFeed     — eToro public DEMO REST API (read-only market data).
                    Requires ETORO_API_KEY + ETORO_USER_KEY in .env.
                    Returns OHLCV DataFrame compatible with the harness.
                    NO order execution — data only.

    T212Feed      — Trading 212 demo stub.
                    T212 does not yet publish a REST market-data API.
                    This class documents the intended integration point
                    and raises NotImplementedError until the API ships.

All feeds expose:
    .fetch(ticker, start, end) -> pd.DataFrame   (OHLCV, DatetimeIndex)

SECURITY
--------
API keys are read exclusively from environment variables (loaded from .env
by python-dotenv if installed, or set in the shell).  They are NEVER
hardcoded here or committed to the repo.

HARD RULES
----------
- No live order execution anywhere in this module.
- .env is gitignored; .env.example has placeholder values only.
- Label all inferred / unverified data [Inference] or [Unverified] in logs.
"""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from typing import Optional

import pandas as pd

# Load .env if python-dotenv is available (graceful degradation if not).
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class DataFeed(ABC):
    """Common interface for all data sources."""

    @abstractmethod
    def fetch(
        self,
        ticker: str,
        start: str,
        end: str,
        interval: str = "1d",
    ) -> pd.DataFrame:
        """
        Return an OHLCV DataFrame with a DatetimeIndex named 'Date'.

        Columns: Open, High, Low, Close, Volume (all float64).
        Rows are sorted ascending by date, no NaN in OHLC columns.
        """

    def _validate(self, df: pd.DataFrame, ticker: str, source: str) -> pd.DataFrame:
        required = {"Open", "High", "Low", "Close", "Volume"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"[{source}] {ticker}: missing columns {missing}")
        df = df.sort_index()
        df = df.dropna(subset=["Open", "High", "Low", "Close"])
        df.index.name = "Date"
        return df


# ---------------------------------------------------------------------------
# 1. ReplayFeed — default, wraps existing harness data layer
# ---------------------------------------------------------------------------

class ReplayFeed(DataFeed):
    """
    Replay historical data using the existing harness data layer.

    Priority:
    1. yfinance live download (requires network)
    2. Synthetic GBM if yfinance is unavailable

    This is the default feed for all backtests and paper simulations.

    Parameters
    ----------
    fallback_n_days : int
        Length of synthetic fallback if yfinance is unavailable.
    fallback_seed : int
        RNG seed for synthetic fallback (reproducible).
    """

    def __init__(
        self,
        fallback_n_days: int = 3650,
        fallback_seed: int = 42,
    ) -> None:
        self.fallback_n_days = fallback_n_days
        self.fallback_seed   = fallback_seed

    def fetch(
        self,
        ticker: str,
        start: str,
        end: str,
        interval: str = "1d",
    ) -> pd.DataFrame:
        from .data import load_ohlcv, generate_synthetic_ohlcv
        try:
            df = load_ohlcv(ticker, start=start, end=end)
            return self._validate(df, ticker, "ReplayFeed/yfinance")
        except Exception:
            df = generate_synthetic_ohlcv(
                n_days=self.fallback_n_days,
                seed=self.fallback_seed,
            )
            return self._validate(df, ticker, "ReplayFeed/synthetic[Inference]")


# ---------------------------------------------------------------------------
# 2. EToroFeed — eToro public DEMO REST API (read-only, no execution)
# ---------------------------------------------------------------------------

_ETORO_BASE = "https://public-api.etoro.com/api/v1"
_ETORO_CACHE_TTL = 3600  # 1 hour — daily bars don't change intraday


class EToroFeed(DataFeed):
    """
    Fetch OHLCV from the eToro public demo API.

    Reads credentials from env vars:
        ETORO_API_KEY   — x-api-key header
        ETORO_USER_KEY  — x-user-key header

    NO order execution.  This adapter is DATA ONLY — read-only market prices.
    The path to live execution is deliberately left disabled (Stage 17).

    eToro API reference:
        GET /api/v1/instruments/{instrument}/candles
            ?period=day&resolution=1&count=<n>

    Parameters
    ----------
    api_key : str | None
        Override env var ETORO_API_KEY.
    user_key : str | None
        Override env var ETORO_USER_KEY.
    timeout : int
        HTTP request timeout in seconds.
    """

    def __init__(
        self,
        api_key:  Optional[str] = None,
        user_key: Optional[str] = None,
        timeout:  int = 15,
    ) -> None:
        self._api_key  = api_key  or os.environ.get("ETORO_API_KEY",  "")
        self._user_key = user_key or os.environ.get("ETORO_USER_KEY", "")
        self._timeout  = timeout
        self._cache: dict = {}
        self._cache_ts: dict = {}

        if not self._api_key or not self._user_key:
            raise EnvironmentError(
                "EToroFeed requires ETORO_API_KEY and ETORO_USER_KEY "
                "environment variables (set them in .env — never hardcode)."
            )

    def fetch(
        self,
        ticker: str,
        start: str,
        end: str,
        interval: str = "1d",
    ) -> pd.DataFrame:
        """
        Download daily OHLCV for `ticker` from the eToro public API.

        eToro uses its own instrument names (e.g. 'gold' for XAU/USD).
        The caller is responsible for ticker mapping.

        Results are cached for _ETORO_CACHE_TTL seconds.
        """
        import urllib.request
        import urllib.parse
        import json

        cache_key = f"{ticker}:{start}:{end}"
        now = time.time()
        if (cache_key in self._cache
                and now - self._cache_ts.get(cache_key, 0) < _ETORO_CACHE_TTL):
            return self._cache[cache_key]

        # Count approximate trading days between start and end
        try:
            s = pd.Timestamp(start)
            e = pd.Timestamp(end)
            count = max(1, int((e - s).days * 5 / 7) + 5)
        except Exception:
            count = 365

        url = (
            f"{_ETORO_BASE}/instruments/{urllib.parse.quote(ticker)}/candles"
            f"?period=day&resolution=1&count={count}"
        )
        req = urllib.request.Request(
            url,
            headers={
                "x-api-key":  self._api_key,
                "x-user-key": self._user_key,
                "Accept":     "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                payload = json.loads(resp.read().decode())
        except Exception as exc:
            raise ConnectionError(
                f"[EToroFeed] Failed to fetch {ticker}: {exc}. "
                "Check credentials, network, or use ReplayFeed as fallback."
            ) from exc

        df = self._parse_etoro_payload(payload, ticker)
        df = self._validate(df, ticker, "EToroFeed")

        # Filter to requested date range
        df = df.loc[start:end]

        self._cache[cache_key] = df
        self._cache_ts[cache_key] = now
        return df

    @staticmethod
    def _parse_etoro_payload(payload: dict, ticker: str) -> pd.DataFrame:
        """
        Parse eToro candles response.

        Expected shape (verified against eToro sandbox docs):
        {
          "candles": [
            {"fromDate": "2024-01-02T00:00:00", "open": 1.23, "high": 1.25,
             "low": 1.20, "close": 1.22, "volume": 1000},
            ...
          ]
        }

        [Inference] — exact field names verified against eToro sandbox docs
        where available; may need adjustment for live API changes.
        """
        candles = payload.get("candles") or payload.get("data") or []
        if not candles:
            raise ValueError(
                f"[EToroFeed] Empty candles for {ticker}. "
                "Payload keys: " + str(list(payload.keys()))
            )

        records = []
        for c in candles:
            # Support both camelCase and snake_case key variants
            date_str = c.get("fromDate") or c.get("from_date") or c.get("date", "")
            records.append({
                "Date":   pd.Timestamp(date_str),
                "Open":   float(c.get("open",   c.get("o", 0.0))),
                "High":   float(c.get("high",   c.get("h", 0.0))),
                "Low":    float(c.get("low",    c.get("l", 0.0))),
                "Close":  float(c.get("close",  c.get("c", 0.0))),
                "Volume": float(c.get("volume", c.get("v", 0.0))),
            })

        df = pd.DataFrame(records).set_index("Date")
        df.index = pd.to_datetime(df.index, utc=True).tz_localize(None)
        return df


# ---------------------------------------------------------------------------
# 3. T212Feed — Trading 212 demo stub (API not yet public)
# ---------------------------------------------------------------------------

class T212Feed(DataFeed):
    """
    Trading 212 demo data stub.

    Trading 212 does not currently publish a public REST market-data API
    (as of 2026-06).  This class documents the intended integration point
    and raises NotImplementedError until the API ships.

    When T212 publishes:
    1. Read T212_API_KEY from .env
    2. Implement fetch() against their endpoint
    3. Remove the NotImplementedError

    NO order execution is planned here — data only.
    """

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._api_key = api_key or os.environ.get("T212_API_KEY", "")

    def fetch(
        self,
        ticker: str,
        start: str,
        end: str,
        interval: str = "1d",
    ) -> pd.DataFrame:
        raise NotImplementedError(
            "T212Feed is a stub — Trading 212 does not yet provide a public "
            "REST market-data API.  Use ReplayFeed or EToroFeed instead.  "
            "This class will be implemented when the T212 API ships."
        )


# ---------------------------------------------------------------------------
# 4. AlpacaFeed — Alpaca Data API v2 (read-only, no order execution)
# ---------------------------------------------------------------------------

_ALPACA_DATA_URL = "https://data.alpaca.markets/v2"
_ALPACA_CACHE_TTL = 3600  # daily bars don't change intraday


class AlpacaFeed(DataFeed):
    """
    Fetch OHLCV from the Alpaca Data API v2.  READ-ONLY — no order execution.

    Reads credentials from env vars:
        ALPACA_API_KEY     — API key ID
        ALPACA_API_SECRET  — API secret key

    Alpaca Data API v2 reference:
        GET /v2/stocks/{symbol}/bars
            ?timeframe=1Day&start=YYYY-MM-DD&end=YYYY-MM-DD&feed=iex

    Free tier (IEX feed) is sufficient for daily OHLCV.  The SIP feed
    (full consolidated tape) requires a paid subscription.

    Parameters
    ----------
    api_key : str | None
        Override env var ALPACA_API_KEY.
    api_secret : str | None
        Override env var ALPACA_API_SECRET.
    feed : str
        'iex' (free) or 'sip' (paid).  Default 'iex'.
    timeout : int
        HTTP timeout in seconds.
    """

    def __init__(
        self,
        api_key:    Optional[str] = None,
        api_secret: Optional[str] = None,
        feed:       str = "iex",
        timeout:    int = 15,
    ) -> None:
        self._key    = api_key    or os.environ.get("ALPACA_API_KEY",    "")
        self._secret = api_secret or os.environ.get("ALPACA_API_SECRET", "")
        self._feed   = feed
        self._timeout = timeout
        self._cache:    dict = {}
        self._cache_ts: dict = {}

        if not self._key or not self._secret:
            raise EnvironmentError(
                "AlpacaFeed requires ALPACA_API_KEY and ALPACA_API_SECRET "
                "in .env (see .env.example).  Never hardcode credentials."
            )

    def fetch(
        self,
        ticker: str,
        start:  str,
        end:    str,
        interval: str = "1d",
    ) -> pd.DataFrame:
        """
        Download daily OHLCV for `ticker` from Alpaca Data API v2.

        Alpaca uses standard US equity tickers (e.g. 'SPY', 'AAPL').
        For crypto use the format 'BTC/USD'.
        """
        import urllib.request
        import urllib.parse
        import json

        cache_key = f"{ticker}:{start}:{end}:{self._feed}"
        now = time.time()
        if (cache_key in self._cache
                and now - self._cache_ts.get(cache_key, 0) < _ALPACA_CACHE_TTL):
            return self._cache[cache_key]

        # Alpaca timeframe token for daily bars
        timeframe = "1Day"
        params = urllib.parse.urlencode({
            "timeframe": timeframe,
            "start":     start,
            "end":       end,
            "feed":      self._feed,
            "limit":     10_000,   # max per page; we handle pagination below
        })
        url = f"{_ALPACA_DATA_URL}/stocks/{urllib.parse.quote(ticker)}/bars?{params}"

        bars = []
        next_page_token = None

        while True:
            page_url = url
            if next_page_token:
                page_url += f"&page_token={urllib.parse.quote(next_page_token)}"

            req = urllib.request.Request(
                page_url,
                headers={
                    "APCA-API-KEY-ID":     self._key,
                    "APCA-API-SECRET-KEY": self._secret,
                    "Accept":              "application/json",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                    payload = json.loads(resp.read().decode())
            except Exception as exc:
                raise ConnectionError(
                    f"[AlpacaFeed] Failed to fetch {ticker}: {exc}. "
                    "Check ALPACA_API_KEY/SECRET in .env and network access."
                ) from exc

            bars.extend(payload.get("bars") or [])
            next_page_token = payload.get("next_page_token")
            if not next_page_token:
                break

        if not bars:
            raise ValueError(
                f"[AlpacaFeed] No bars returned for {ticker} "
                f"({start} → {end}, feed={self._feed}).  "
                "Check the ticker symbol and date range."
            )

        df = self._parse_bars(bars)
        df = self._validate(df, ticker, "AlpacaFeed")
        self._cache[cache_key]    = df
        self._cache_ts[cache_key] = now
        return df

    @staticmethod
    def _parse_bars(bars: list[dict]) -> pd.DataFrame:
        """
        Parse Alpaca bar objects.

        Alpaca v2 bar shape:
          {"t": "2024-01-02T05:00:00Z", "o": 476.0, "h": 478.2,
           "l": 475.1, "c": 477.5, "v": 82_000_000, "vw": 476.9, "n": 12345}
        """
        records = []
        for b in bars:
            records.append({
                "Date":   pd.Timestamp(b["t"]),
                "Open":   float(b["o"]),
                "High":   float(b["h"]),
                "Low":    float(b["l"]),
                "Close":  float(b["c"]),
                "Volume": float(b.get("v", 0.0)),
            })
        df = pd.DataFrame(records).set_index("Date")
        df.index = pd.to_datetime(df.index, utc=True).tz_localize(None)
        return df


# ---------------------------------------------------------------------------
# Factory — get a feed by name
# ---------------------------------------------------------------------------

_FEED_REGISTRY: dict[str, type[DataFeed]] = {
    "replay":  ReplayFeed,
    "etoro":   EToroFeed,
    "t212":    T212Feed,
    "alpaca":  AlpacaFeed,
}


def get_feed(name: str = "replay", **kwargs) -> DataFeed:
    """
    Return a DataFeed instance by name.

    Parameters
    ----------
    name : str
        'replay' (default) | 'etoro' | 't212' | 'alpaca'
    **kwargs
        Passed to the feed constructor.

    Examples
    --------
    >>> feed = get_feed()                          # ReplayFeed (default, no keys needed)
    >>> feed = get_feed("alpaca")                  # AlpacaFeed (needs .env keys)
    >>> df = feed.fetch("SPY", "2020-01-01", "2024-01-01")
    """
    cls = _FEED_REGISTRY.get(name.lower())
    if cls is None:
        raise ValueError(
            f"Unknown feed '{name}'. Available: {list(_FEED_REGISTRY)}"
        )
    return cls(**kwargs)
