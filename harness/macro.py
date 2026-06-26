"""
Point-in-time macro loader for the ablation framework.

Downloads five series (^VIX, UUP with DX-Y.NYB fallback, ^TNX, GDX, GLD)
from yfinance and returns them aligned to a caller-supplied price index,
lagged by one session so that at bar T the strategy sees only values known
as of T-1 close.

LOOK-AHEAD RULE
---------------
Every column is shifted forward by one bar (.shift(1)) before being returned.
This is *additive* to the engine's own 1-bar execution lag:
    macro(T-1) → signal(T) → position(T+1)
Do not undo this shift inside a strategy function.

Fail-soft: any ticker that fails to download returns NaN for all its rows.
The caller (regime()) must handle None/NaN inputs.

Field names
-----------
vix           : ^VIX close
uup           : UUP close (dollar-bullish ETF); falls back to DX-Y.NYB
nominal_10y   : ^TNX -- 10-year NOMINAL Treasury yield. Do not treat as real.
gdx_gld_ratio : GDX close / GLD close
"""

from __future__ import annotations

import math
import threading
import time
from typing import Optional

import numpy as np
import pandas as pd

_cache: dict = {"data": None, "ts": 0.0}
_TTL: int = 3600  # seconds — daily bars don't change intraday
_lock: threading.Lock = threading.Lock()


# ---------------------------------------------------------------------------
# Internal download helper (mirrors app.py pattern)
# ---------------------------------------------------------------------------

def _timed_download(ticker: str, _timeout: int = 20) -> Optional[pd.Series]:
    """Download one ticker's full Close history in a daemon thread with timeout.

    Returns None on failure (timeout, network error, empty data).
    """
    result: list = [None]
    error: list = [None]

    def _dl() -> None:
        try:
            import yfinance as yf
            raw = yf.download(ticker, period="max", interval="1d",
                              progress=False, auto_adjust=True)
            if raw.empty:
                return
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.droplevel(1)
            result[0] = raw["Close"].dropna().sort_index()
        except Exception as exc:
            error[0] = exc

    t = threading.Thread(target=_dl, daemon=True)
    t.start()
    t.join(_timeout)
    if t.is_alive() or error[0] is not None:
        return None
    return result[0]


# ---------------------------------------------------------------------------
# Fetch all macro series (raw, not yet aligned)
# ---------------------------------------------------------------------------

def _fetch_all() -> dict[str, pd.Series]:
    """Download all macro series; fail-soft per ticker."""
    series: dict[str, pd.Series] = {}

    # VIX
    vix = _timed_download("^VIX")
    series["vix"] = vix if vix is not None else pd.Series(dtype=float)

    # UUP (USD bull ETF, liquid proxy for DXY) with DX-Y.NYB fallback
    uup = _timed_download("UUP")
    if uup is None or len(uup) < 100:
        uup = _timed_download("DX-Y.NYB")
    series["uup"] = uup if uup is not None else pd.Series(dtype=float)

    # 10-year nominal Treasury yield (NOT real yield)
    tnx = _timed_download("^TNX")
    series["nominal_10y"] = tnx if tnx is not None else pd.Series(dtype=float)

    # GDX and GLD for ratio
    gdx = _timed_download("GDX")
    gld = _timed_download("GLD")
    series["gdx"] = gdx if gdx is not None else pd.Series(dtype=float)
    series["gld_raw"] = gld if gld is not None else pd.Series(dtype=float)

    return series


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_macro(
    price_index: pd.DatetimeIndex,
    force: bool = False,
) -> pd.DataFrame:
    """
    Return a point-in-time macro DataFrame aligned to ``price_index``.

    Parameters
    ----------
    price_index : pd.DatetimeIndex
        The trading-day index of the price series the strategy runs on.
        Macro values are aligned (ffill) then lagged to this index.
    force : bool
        Re-download even if the cache is fresh.

    Returns
    -------
    pd.DataFrame with columns:
        vix, uup, nominal_10y, gdx_gld_ratio

    Look-ahead guarantee
    --------------------
    Every column is .shift(1)-ed before being returned. Row T holds the
    value that was known at T-1 close. NaN on the first bar of each series.

    Fail-soft: a ticker that fails to download produces NaN rows for that
    column. The ablation runner checks coverage; regime() must handle None.
    """
    global _cache

    now = time.time()
    with _lock:
        if not force and _cache["data"] is not None and (now - _cache["ts"]) < _TTL:
            raw = _cache["data"]
        else:
            raw = _fetch_all()
            _cache["data"] = raw
            _cache["ts"] = now

    def _align(s: Optional[pd.Series]) -> pd.Series:
        if s is None or (hasattr(s, "empty") and s.empty):
            return pd.Series(float("nan"), index=price_index)
        aligned = s.reindex(price_index).ffill()
        # Replace any remaining leading NaN with NaN (don't bfill — that's look-ahead)
        return aligned

    vix = _align(raw.get("vix"))
    uup = _align(raw.get("uup"))
    nominal_10y = _align(raw.get("nominal_10y"))
    gdx = _align(raw.get("gdx"))
    gld_r = _align(raw.get("gld_raw"))

    # GDX/GLD ratio — NaN where either leg is missing or GLD is zero
    with np.errstate(divide="ignore", invalid="ignore"):
        gdx_gld = (gdx / gld_r.replace(0.0, float("nan"))).where(
            gld_r.notna() & gdx.notna(), other=float("nan")
        )

    df = pd.DataFrame(
        {
            "vix": vix,
            "uup": uup,
            "nominal_10y": nominal_10y,
            "gdx_gld_ratio": gdx_gld,
        },
        index=price_index,
    )

    # *** LOOK-AHEAD GUARD ***
    # Shift every column forward by one session. At bar T the strategy
    # sees T-1 values. This is separate from the engine's own 1-bar
    # execution lag (signal[T] → position[T+1]).
    df = df.shift(1)

    return df
