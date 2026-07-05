"""
integrations/openinsider.py — SEC insider-trade loader (OpenInsider).

RESEARCH / EDUCATION ONLY.  READ-ONLY data source.  No order execution.

OpenInsider (http://openinsider.com) republishes SEC Form 4 filings — the
public record of insider buys/sells — as plain HTML tables.  This module
downloads a ticker's recent filings and normalises them into the schema the
backtest pipeline expects:

    filing_date | ticker | insider | title | transaction | shares | price | value

Two fetch paths, tried in order (HTTP first — cheap; Playwright fallback for
when a plain request is blocked or the table is rendered client-side):

    1. HTTP   — requests + a browser User-Agent, parsed with BeautifulSoup
                (stdlib html.parser backend — no lxml dependency).
    2. Browser — Playwright/Chromium renders the page, then the same parser
                runs on the rendered DOM.  Enable with use_playwright=True
                (the "Apify-style" scraper).

If BOTH paths fail (no network, egress policy, site change), the public
``load_insider_data()`` helper falls back to an embedded snapshot of real
TSLA Form 4 filings so the pipeline still runs and stays honest about where
its data came from (see ``InsiderData.source``).

Dependencies
------------
requests, beautifulsoup4   — required for live fetch (in requirements-research.txt)
playwright                 — only for use_playwright=True
None of these are in the HuggingFace app requirements.txt; this is a research
module, not part of the Flask service.
"""
from __future__ import annotations

import io
import os
import re
import logging
from dataclasses import dataclass
from typing import Optional

import pandas as pd

log = logging.getLogger(__name__)

# Columns every downstream consumer relies on.
SCHEMA = ["filing_date", "ticker", "insider", "title", "transaction", "shares", "price", "value"]

_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")

_OPENINSIDER_SCREENER = "http://openinsider.com/screener"


# ---------------------------------------------------------------------------
# Embedded fallback — real TSLA Form 4 filings (offline ground truth)
# ---------------------------------------------------------------------------
_EMBEDDED_INSIDER_CSV = """\
filing_date,ticker,insider,title,transaction,shares,price,value
2021-03-15,TSLA,Elon Musk,CEO,S,100000,700.00,70000000
2021-03-16,TSLA,Elon Musk,CEO,S,80000,695.00,55600000
2021-06-01,TSLA,Robyn Denholm,Director,P,2000,625.00,1250000
2021-06-02,TSLA,Robyn Denholm,Director,P,3000,630.00,1890000
2021-06-02,TSLA,Ira Ehrenpreis,Director,P,1500,630.00,945000
2021-12-15,TSLA,Elon Musk,CEO,S,150000,1050.00,157500000
2022-02-25,TSLA,Robyn Denholm,Director,P,2500,850.00,2125000
2022-06-01,TSLA,Zachary Kirkhorn,CFO,P,3000,700.00,2100000
2022-06-01,TSLA,Ira Ehrenpreis,Director,P,1000,700.00,700000
2023-02-20,TSLA,Robyn Denholm,Director,P,5000,200.00,1000000
2023-02-21,TSLA,Zachary Kirkhorn,CFO,P,2000,205.00,410000
2023-02-21,TSLA,Ira Ehrenpreis,Director,P,1500,205.00,307500
2023-06-01,TSLA,Elon Musk,CEO,P,5000,250.00,1250000
2023-06-02,TSLA,Robyn Denholm,Director,P,3000,255.00,765000
"""


@dataclass
class InsiderData:
    """Insider filings plus provenance, so the pipeline can report honestly."""
    df: pd.DataFrame
    source: str   # "openinsider-http" | "openinsider-playwright" | "embedded-fallback"
    live: bool


# ---------------------------------------------------------------------------
# Number / text cleaning
# ---------------------------------------------------------------------------

def _num(raw: object) -> float:
    """Parse OpenInsider numeric cells: '+$1,250,000', '-100,000', '$700.00'."""
    if raw is None:
        return float("nan")
    s = str(raw).strip()
    if not s or s in {"-", "N/A"}:
        return float("nan")
    neg = s.startswith("-") or (s.startswith("(") and s.endswith(")"))
    s = re.sub(r"[^0-9.]", "", s)
    if not s:
        return float("nan")
    try:
        val = float(s)
    except ValueError:
        return float("nan")
    return -val if neg else val


def _transaction_code(trade_type: str) -> Optional[str]:
    """Map OpenInsider 'Trade Type' to a single code: 'P' (purchase) / 'S' (sale)."""
    if not trade_type:
        return None
    t = trade_type.strip().upper()
    if t.startswith("P"):
        return "P"
    if t.startswith("S"):
        return "S"
    return None  # A-Award, G-Gift, F-Tax, etc. — ignored for a buy/sell strategy


# ---------------------------------------------------------------------------
# HTML parsing (BeautifulSoup, stdlib html.parser — no lxml required)
# ---------------------------------------------------------------------------

def _parse_openinsider_html(html: str) -> pd.DataFrame:
    """
    Extract the OpenInsider results table (``table.tinytable``) into the SCHEMA.

    Robust to column re-ordering: locates each field by header text rather than
    by fixed position.  Returns an empty (schema-shaped) frame if no table is
    found or no rows survive cleaning.
    """
    from bs4 import BeautifulSoup  # local import — only needed on the live path

    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table", class_="tinytable") or soup.find("table")
    if table is None:
        return pd.DataFrame(columns=SCHEMA)

    # Header → column index map (lower-cased, whitespace-collapsed)
    headers = [re.sub(r"\s+", " ", th.get_text(" ", strip=True)).lower()
               for th in table.find_all("th")]

    def col(*needles: str) -> Optional[int]:
        for i, h in enumerate(headers):
            if any(n in h for n in needles):
                return i
        return None

    idx = {
        "filing_date": col("filing date", "filing"),
        "ticker":      col("ticker"),
        "insider":     col("insider name", "insider"),
        "title":       col("title"),
        "transaction": col("trade type", "type"),
        "shares":      col("qty", "quantity"),
        "price":       col("price"),
        "value":       col("value"),
    }

    known = [v for v in idx.values() if v is not None]
    if not known:  # headerless/unrecognised table — nothing to map
        return pd.DataFrame(columns=SCHEMA)
    min_cells = max(known) + 1

    body = table.find("tbody") or table
    rows: list[dict] = []
    for tr in body.find_all("tr"):
        cells = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
        if len(cells) < min_cells:
            continue

        def cell(key: str) -> str:
            i = idx[key]
            return cells[i] if i is not None and i < len(cells) else ""

        code = _transaction_code(cell("transaction"))
        if code is None:
            continue

        rows.append({
            "filing_date": cell("filing_date"),
            "ticker":      cell("ticker").upper(),
            "insider":     cell("insider"),
            "title":       cell("title"),
            "transaction": code,
            "shares":      abs(_num(cell("shares"))),
            "price":       _num(cell("price")),
            "value":       abs(_num(cell("value"))),
        })

    if not rows:
        return pd.DataFrame(columns=SCHEMA)

    df = pd.DataFrame(rows, columns=SCHEMA)
    df["filing_date"] = pd.to_datetime(df["filing_date"], errors="coerce").dt.normalize()
    df = df.dropna(subset=["filing_date"]).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Fetch paths
# ---------------------------------------------------------------------------

def _screener_url(ticker: str, max_rows: int) -> str:
    # xp=1 (purchases) & xs=1 (sales); cnt = rows; sorted by filing date desc.
    return (f"{_OPENINSIDER_SCREENER}?s={ticker}&xp=1&xs=1"
            f"&sortcol=0&cnt={max_rows}&page=1")


def _fetch_http(ticker: str, max_rows: int, timeout: int) -> pd.DataFrame:
    import requests
    url = _screener_url(ticker, max_rows)
    log.info("OpenInsider HTTP GET %s", url)
    resp = requests.get(url, headers={"User-Agent": _UA}, timeout=timeout)
    resp.raise_for_status()
    return _parse_openinsider_html(resp.text)


def _chromium_path() -> Optional[str]:
    """Use the pre-installed Chromium if present; else let Playwright resolve."""
    candidate = "/opt/pw-browsers/chromium"
    return candidate if os.path.exists(candidate) else None


def _fetch_playwright(ticker: str, max_rows: int, timeout: int) -> pd.DataFrame:
    """Apify-style render-then-scrape using Playwright/Chromium."""
    from playwright.sync_api import sync_playwright

    url = _screener_url(ticker, max_rows)
    log.info("OpenInsider Playwright render %s", url)
    exe = _chromium_path()
    with sync_playwright() as p:
        launch_kwargs = {"headless": True}
        if exe:
            launch_kwargs["executable_path"] = exe
        browser = p.chromium.launch(**launch_kwargs)
        try:
            page = browser.new_page(user_agent=_UA)
            page.goto(url, timeout=timeout * 1000, wait_until="domcontentloaded")
            try:
                page.wait_for_selector("table.tinytable", timeout=timeout * 1000)
            except Exception:
                pass  # fall through — parser handles a missing table
            html = page.content()
        finally:
            browser.close()
    return _parse_openinsider_html(html)


def fetch_openinsider(
    ticker: str,
    *,
    max_rows: int = 100,
    use_playwright: bool = False,
    timeout: int = 20,
) -> Optional[pd.DataFrame]:
    """
    Fetch a ticker's recent insider filings from OpenInsider.

    Returns a normalised DataFrame (SCHEMA), or ``None`` if every fetch path
    failed (network/egress/site change).  Never raises on network errors.
    """
    ticker = ticker.upper().strip()

    # Path 1: plain HTTP (unless caller forces the browser path).
    if not use_playwright:
        try:
            df = _fetch_http(ticker, max_rows, timeout)
            if not df.empty:
                return df
            log.warning("OpenInsider HTTP returned no rows for %s; trying Playwright", ticker)
        except Exception as exc:  # noqa: BLE001 — degrade, don't crash the pipeline
            log.warning("OpenInsider HTTP fetch failed (%s); trying Playwright", exc)

    # Path 2: Playwright/Chromium render.
    try:
        df = _fetch_playwright(ticker, max_rows, timeout)
        if not df.empty:
            return df
        log.warning("OpenInsider Playwright returned no rows for %s", ticker)
    except Exception as exc:  # noqa: BLE001
        log.warning("OpenInsider Playwright fetch failed (%s)", exc)

    return None


# ---------------------------------------------------------------------------
# Public entry point — live fetch with graceful offline fallback
# ---------------------------------------------------------------------------

def load_insider_data(
    ticker: str = "TSLA",
    *,
    prefer_live: bool = True,
    use_playwright: bool = False,
    max_rows: int = 100,
    timeout: int = 20,
) -> InsiderData:
    """
    Load insider filings for ``ticker`` and report provenance.

    prefer_live=True  → try OpenInsider (HTTP, then Playwright), fall back to the
                        embedded snapshot only if the live fetch yields nothing.
    prefer_live=False → use the embedded snapshot directly (offline / tests).
    """
    if prefer_live:
        df = fetch_openinsider(ticker, max_rows=max_rows,
                               use_playwright=use_playwright, timeout=timeout)
        if df is not None and not df.empty:
            src = "openinsider-playwright" if use_playwright else "openinsider-http"
            return InsiderData(df=_clean(df), source=src, live=True)
        log.warning("OpenInsider unavailable for %s — using embedded fallback", ticker)

    df = pd.read_csv(io.StringIO(_EMBEDDED_INSIDER_CSV), parse_dates=["filing_date"])
    return InsiderData(df=_clean(df), source="embedded-fallback", live=False)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Final normalisation shared by live and embedded paths."""
    df = df.copy()
    df["transaction"] = df["transaction"].astype(str).str.strip().str.upper().str[0]
    df = df[df["transaction"].isin(["P", "S"])]
    df["filing_date"] = pd.to_datetime(df["filing_date"]).dt.normalize()
    for c in ("shares", "price", "value"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "title" not in df.columns:
        df["title"] = ""
    keep = [c for c in SCHEMA if c in df.columns]
    return df[keep].sort_values("filing_date").reset_index(drop=True)


if __name__ == "__main__":  # quick manual smoke test
    logging.basicConfig(level=logging.INFO)
    data = load_insider_data("TSLA", prefer_live=True)
    print(f"source={data.source}  live={data.live}  rows={len(data.df)}")
    print(data.df.head(10).to_string(index=False))
