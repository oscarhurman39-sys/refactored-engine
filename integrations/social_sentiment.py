"""
integrations/social_sentiment.py — social-media sentiment loader + FinBERT scorer.

RESEARCH / EDUCATION ONLY.  READ-ONLY.  No order execution.

Produces a daily sentiment table for a ticker:

    date | mentions | sentiment        (sentiment in [-1, +1], + = bullish)

Sources, in priority order (``source="auto"``):

    1. csv      — a PRE-DOWNLOADED, point-in-time CSV of posts (date,text).
                  THIS IS THE ONLY HISTORICALLY HONEST SOURCE (see warning).
    2. reddit   — live pull from Reddit's public JSON search endpoint.
                  Valid for FORWARD / paper signals only — NOT for backtests.
    3. synthetic — deterministic noise, clearly labelled, so the pipeline runs
                  offline.  Never mistake this for a real edge.

Each post's text is scored by FinBERT (ProsusAI/finbert) if `transformers` +
`torch` are installed; otherwise a transparent keyword-lexicon fallback is used
(and `SentimentData.scorer` says which ran).

╔══════════════════════════════════════════════════════════════════════════╗
║  LOOK-AHEAD / POINT-IN-TIME WARNING — read before trusting any backtest.  ║
║                                                                          ║
║  You CANNOT reconstruct 2021-2023 social sentiment by scraping today.    ║
║  A live scrape returns only currently-surviving posts: deleted/removed   ║
║  content is gone and viral posts are over-represented (survivorship +    ║
║  popularity bias).  Worse, search relevance ranking is computed with     ║
║  TODAY's information, leaking the future into the past.                  ║
║                                                                          ║
║  For a historical backtest, use a TRUE point-in-time archive captured    ║
║  as-of each date (e.g. a Pushshift dump, an academic dataset, or a       ║
║  vendor feed) and load it via source="csv".  The reddit path here is for ║
║  generating a LIVE / forward sentiment signal on paper, not for          ║
║  evaluating historical performance.                                      ║
╚══════════════════════════════════════════════════════════════════════════╝

Dependencies (research-only, NOT in the HuggingFace app requirements.txt):
    requests                      — reddit path
    transformers, torch           — real FinBERT scoring (optional)
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")

_FINBERT_MODEL = "ProsusAI/finbert"


@dataclass
class SentimentData:
    """Daily sentiment frame plus provenance for honest reporting."""
    df: pd.DataFrame                 # columns: date, mentions, sentiment
    source: str                      # "csv" | "reddit" | "synthetic"
    scorer: str                      # "finbert" | "lexicon"
    live: bool
    point_in_time: bool              # True only when source is a real PIT archive
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# FinBERT scorer (lazy, optional) with a transparent lexicon fallback
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _load_finbert():
    """Load FinBERT once.  Returns the pipeline, or None if deps are missing."""
    try:
        from transformers import pipeline  # heavy; imported only on demand
    except Exception as exc:  # noqa: BLE001
        log.warning("transformers/torch unavailable (%s) — using lexicon scorer", exc)
        return None
    try:
        log.info("Loading FinBERT (%s) …", _FINBERT_MODEL)
        return pipeline("sentiment-analysis", model=_FINBERT_MODEL, device=-1, truncation=True)
    except Exception as exc:  # noqa: BLE001 — offline / download blocked
        log.warning("FinBERT load failed (%s) — using lexicon scorer", exc)
        return None


# A deliberately small, transparent lexicon.  This is a FALLBACK, not a model —
# FinBERT is far better.  WSB slang ("moon", "tendies", "bagholder") is included
# because FinBERT itself (trained on formal financial news) handles it poorly.
_BULL = {
    "moon", "mooning", "rocket", "buy", "buying", "bought", "long", "calls",
    "bull", "bullish", "rally", "rallied", "breakout", "squeeze", "tendies",
    "up", "soar", "soaring", "surge", "gain", "gains", "green", "rip", "ripping",
    "undervalued", "beat", "beats", "strong", "winning", "diamond", "hold", "hodl",
}
_BEAR = {
    "crash", "crashing", "sell", "selling", "sold", "short", "shorts", "puts",
    "bear", "bearish", "dump", "dumping", "drop", "dropping", "tank", "tanking",
    "down", "fall", "falling", "plunge", "loss", "losses", "red", "bagholder",
    "overvalued", "miss", "misses", "weak", "fraud", "bankrupt", "rug", "rugpull",
}


def _lexicon_score(text: str) -> float:
    """Crude bull/bear word balance in [-1, 1].  Transparent fallback only."""
    if not text:
        return 0.0
    words = [w.strip(".,!?$#@()[]\"'").lower() for w in str(text).split()]
    b = sum(w in _BULL for w in words)
    s = sum(w in _BEAR for w in words)
    if b + s == 0:
        return 0.0
    return (b - s) / (b + s)


def _finbert_score_one(result: dict) -> float:
    label = result.get("label", "").lower()
    score = float(result.get("score", 0.0))
    if label == "positive":
        return score
    if label == "negative":
        return -score
    return 0.0


def score_texts(texts: list[str]) -> tuple[list[float], str]:
    """
    Score a list of texts → (scores in [-1,1], scorer_name).

    Uses FinBERT if available (batched), else the lexicon fallback.
    """
    texts = [t if isinstance(t, str) else "" for t in texts]
    pipe = _load_finbert()
    if pipe is None:
        return [_lexicon_score(t) for t in texts], "lexicon"
    try:
        out = pipe(texts, batch_size=16)
        return [_finbert_score_one(r) for r in out], "finbert"
    except Exception as exc:  # noqa: BLE001
        log.warning("FinBERT scoring failed mid-run (%s) — lexicon fallback", exc)
        return [_lexicon_score(t) for t in texts], "lexicon"


# Kept for API compatibility with the original script's ``finbert_score(text)``.
def finbert_score(text: str) -> float:
    """Score a single string in [-1, 1] (bullish positive)."""
    scores, _ = score_texts([text])
    return scores[0]


# ---------------------------------------------------------------------------
# Raw post loaders → DataFrame[date, text]
# ---------------------------------------------------------------------------

def load_posts_csv(path: str, *, text_col: str = "text", date_col: str = "date") -> pd.DataFrame:
    """Load a pre-downloaded point-in-time CSV of posts (date,text)."""
    df = pd.read_csv(path)
    if date_col not in df.columns or text_col not in df.columns:
        raise ValueError(f"CSV must have '{date_col}' and '{text_col}' columns; got {list(df.columns)}")
    out = pd.DataFrame({
        "date": pd.to_datetime(df[date_col], errors="coerce").dt.normalize(),
        "text": df[text_col].astype(str),
    }).dropna(subset=["date"])
    return out.reset_index(drop=True)


def fetch_reddit_posts(
    query: str,
    *,
    subreddit: str = "wallstreetbets",
    limit: int = 200,
    timeout: int = 20,
) -> pd.DataFrame:
    """
    Live pull from Reddit's public JSON search endpoint → DataFrame[date, text].

    NOTE: forward/live use only — see the point-in-time warning at the top of
    this module.  Returns an empty frame on any network failure (never raises).
    """
    import requests

    url = f"https://www.reddit.com/r/{subreddit}/search.json"
    params = {"q": query, "restrict_sr": 1, "sort": "new", "limit": min(limit, 100), "t": "all"}
    rows: list[dict] = []
    after = None
    try:
        for _ in range((limit // 100) + 1):
            if after:
                params["after"] = after
            resp = requests.get(url, params=params, headers={"User-Agent": _UA}, timeout=timeout)
            resp.raise_for_status()
            data = resp.json().get("data", {})
            children = data.get("children", [])
            if not children:
                break
            for c in children:
                d = c.get("data", {})
                created = d.get("created_utc")
                title = d.get("title", "") or ""
                body = d.get("selftext", "") or ""
                if created is None:
                    continue
                rows.append({
                    "date": pd.Timestamp(float(created), unit="s").normalize(),
                    "text": (title + " " + body).strip(),
                })
            after = data.get("after")
            if not after:
                break
            time.sleep(1)  # be polite to Reddit
    except Exception as exc:  # noqa: BLE001
        log.warning("Reddit fetch failed (%s) — returning empty", exc)
        return pd.DataFrame(columns=["date", "text"])

    return pd.DataFrame(rows, columns=["date", "text"])


def _synthetic_posts(start: str, end: str, *, seed: int = 42) -> pd.DataFrame:
    """Deterministic synthetic posts so the pipeline runs offline. NOT real data."""
    dates = pd.date_range(start, end, freq="D")
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    bull = ["to the moon 🚀", "loading calls", "diamond hands hold", "breakout incoming", "this rips tomorrow"]
    bear = ["puts printing", "this dumps", "bagholders crying", "overvalued crash soon", "selling everything"]
    neutral = ["earnings next week", "what do you think", "any news today", "watching closely", "sideways chop"]
    for d in dates:
        n = rng.poisson(2)
        for _ in range(n):
            r = rng.random()
            pool = bull if r < 0.45 else bear if r < 0.65 else neutral
            rows.append({"date": d.normalize(), "text": str(rng.choice(pool))})
    return pd.DataFrame(rows, columns=["date", "text"])


# ---------------------------------------------------------------------------
# Aggregation: posts → daily mentions + mean sentiment
# ---------------------------------------------------------------------------

def aggregate_daily(posts: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """
    Score each post and aggregate to daily mentions + mean sentiment.

    Returns (DataFrame[date, mentions, sentiment], scorer_name).
    """
    if posts is None or posts.empty:
        return pd.DataFrame(columns=["date", "mentions", "sentiment"]), "none"

    scores, scorer = score_texts(posts["text"].tolist())
    work = posts.copy()
    work["score"] = scores
    daily = work.groupby("date").agg(
        mentions=("text", "size"),
        sentiment=("score", "mean"),
    ).reset_index()
    return daily, scorer


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def fetch_sentiment_data(
    start: str,
    end: str,
    ticker: str = "TSLA",
    *,
    source: str = "auto",          # "auto" | "csv" | "reddit" | "synthetic"
    csv_path: Optional[str] = None,
    subreddit: str = "wallstreetbets",
    limit: int = 200,
) -> SentimentData:
    """
    Build a daily sentiment table for ``ticker`` between ``start`` and ``end``.

    Drop-in replacement for the original script's ``fetch_sentiment_data`` — same
    columns (date, mentions, sentiment) — but backed by real loaders + FinBERT,
    with honest provenance and graceful offline fallback.
    """
    notes: list[str] = []
    query = f"{ticker}"

    def _finish(posts, src, live, pit, extra_notes=()):
        notes.extend(extra_notes)
        daily, scorer = aggregate_daily(posts)
        if daily.empty:
            # last-resort synthetic so downstream never crashes
            notes.append(f"{src} produced no rows — falling back to synthetic")
            posts = _synthetic_posts(start, end)
            daily, scorer = aggregate_daily(posts)
            src, live, pit = "synthetic", False, False
        return SentimentData(df=daily, source=src, scorer=scorer,
                             live=live, point_in_time=pit, notes=notes)

    if source in ("csv",) or (source == "auto" and csv_path):
        try:
            posts = load_posts_csv(csv_path)
            posts = posts[(posts["date"] >= pd.Timestamp(start)) & (posts["date"] <= pd.Timestamp(end))]
            return _finish(posts, "csv", live=False, pit=True,
                           extra_notes=[f"point-in-time CSV: {csv_path}"])
        except Exception as exc:  # noqa: BLE001
            notes.append(f"CSV load failed ({exc})")
            if source == "csv":
                return _finish(pd.DataFrame(columns=["date", "text"]), "csv", False, True)

    if source in ("reddit",) or source == "auto":
        posts = fetch_reddit_posts(query, subreddit=subreddit, limit=limit)
        posts = posts[(posts["date"] >= pd.Timestamp(start)) & (posts["date"] <= pd.Timestamp(end))] \
            if not posts.empty else posts
        if not posts.empty:
            return _finish(posts, "reddit", live=True, pit=False, extra_notes=[
                "reddit = LIVE scrape: valid for forward signals only, NOT historical backtest "
                "(see point-in-time warning)",
            ])
        notes.append("reddit returned no rows (network/egress or no matches)")

    # Final fallback.
    return _finish(_synthetic_posts(start, end), "synthetic", live=False, pit=False,
                   extra_notes=["synthetic data — placeholder, NOT a real edge"])


if __name__ == "__main__":  # quick manual smoke test
    logging.basicConfig(level=logging.INFO)
    sd = fetch_sentiment_data("2021-01-01", "2024-01-01", "TSLA", source="auto")
    print(f"source={sd.source}  scorer={sd.scorer}  live={sd.live}  PIT={sd.point_in_time}")
    for n in sd.notes:
        print("  note:", n)
    print(sd.df.head(10).to_string(index=False))
