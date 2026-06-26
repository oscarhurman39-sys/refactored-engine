"""
research.py — lightweight news-sentiment research aggregator.

RESEARCH / EDUCATION ONLY.
This module reads PUBLIC RSS news headlines (Google News search feeds —
designed for syndication, no API key, no login, no page-body scraping)
and applies a naive keyword sentiment lexicon to gauge a directional
"gold bias" from current headlines about gold, US politics (Trump),
geopolitical tension and the Federal Reserve.

It does NOT place trades, connect to a broker, hold API trading keys,
or constitute financial advice. It is a toy signal whose only purpose is
to be marginally more informed than a coin flip — and to be transparent
about how it got there.

Design notes
------------
* Pure stdlib (urllib + xml.etree) — no extra dependencies to break the
  HuggingFace build.
* A background daemon thread refreshes the cache every hour so the HTTP
  request path never blocks the single gunicorn worker on network I/O.
* Every feed fetch is wrapped in a tight timeout; partial failures
  degrade gracefully to whatever was last cached.
"""

from __future__ import annotations

import re
import threading
import time
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from html import unescape

# ---------------------------------------------------------------------------
# Sources — public Google News RSS search feeds (no key required)
# ---------------------------------------------------------------------------

_UA = ("Mozilla/5.0 (compatible; BotBaseResearch/1.0; "
       "+research-education-only)")

_FEEDS = {
    "gold": "https://news.google.com/rss/search?q=gold%20price%20when:2d&hl=en-US&gl=US&ceid=US:en",
    "dollar": "https://news.google.com/rss/search?q=(US%20dollar%20DXY%20OR%20dollar%20index%20OR%20USD%20strength)%20when:2d&hl=en-US&gl=US&ceid=US:en",
    "geopolitics": "https://news.google.com/rss/search?q=(geopolitical%20tension%20OR%20war%20OR%20sanctions%20OR%20conflict)%20when:2d&hl=en-US&gl=US&ceid=US:en",
    "fed": "https://news.google.com/rss/search?q=Federal%20Reserve%20interest%20rates%20when:2d&hl=en-US&gl=US&ceid=US:en",
}

# ---------------------------------------------------------------------------
# Sentiment lexicon — FROM THE PERSPECTIVE OF GOLD (a safe-haven asset).
#   bullish = fear / inflation / dovish / weak-dollar  -> good for gold
#   bearish = calm / hawkish / strong-dollar / risk-on -> bad for gold
# Multi-word phrases are matched as substrings of the lowercased text.
# ---------------------------------------------------------------------------

_BULLISH = [
    "war", "tension", "conflict", "escalat", "sanction", "crisis", "uncertain",
    "inflation", "recession", "fear", "turmoil", "attack", "strike", "threat",
    "rate cut", "dovish", "weak dollar", "safe haven", "safe-haven", "geopolitical",
    "tariff", "trade war", "default", "downgrade", "stagflation", "unrest",
    "instability", "nuclear", "missile", "invasion", "shutdown", "deficit",
    "record high gold", "gold surges", "gold jumps", "gold rallies", "gold soars",
    "haven demand", "dollar falls", "dollar weakens", "rate-cut",
]
_BEARISH = [
    "rate hike", "hawkish", "strong dollar", "risk-on", "stocks rally", "calm",
    "ceasefire", "peace deal", "agreement reached", "resolution", "easing tension",
    "cooling", "soft landing", "optimism", "recovery", "stability", "dollar rises",
    "dollar strengthens", "gold falls", "gold drops", "gold slips", "gold tumbles",
    "selloff in gold", "profit-taking", "rate-hike",
]

# ---------------------------------------------------------------------------
# State (process-local cache + background refresher)
# ---------------------------------------------------------------------------

_cache: dict = {}
_ts: float = 0.0
_TTL: int = 3600           # 1 hour
_lock = threading.Lock()
_scheduler_started = False


def _fetch_feed(url: str, timeout: float = 6.0) -> list[dict]:
    """Fetch + parse one RSS feed into a list of {title, link, source, ts}."""
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    root = ET.fromstring(raw)
    items = []
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        if not title:
            continue
        link = (it.findtext("link") or "").strip()
        pub = (it.findtext("pubDate") or "").strip()
        src_el = it.find("source")
        source = (src_el.text.strip() if src_el is not None and src_el.text else "")
        # Google News titles end with " - Source"; split it off for cleanliness
        if not source and " - " in title:
            title, source = title.rsplit(" - ", 1)
        items.append({
            "title": unescape(title),
            "link": link,
            "source": unescape(source) or "news",
            "pub": pub,
        })
    return items


def _score_text(text: str) -> int:
    """Net sentiment for one headline, from gold's perspective."""
    t = text.lower()
    score = 0
    for w in _BULLISH:
        if w in t:
            score += 1
    for w in _BEARISH:
        if w in t:
            score -= 1
    # clamp a single headline's influence so one ranty title can't dominate
    return max(-3, min(3, score))


def _label(bias: int) -> str:
    if bias >= 45:
        return "STRONG BULLISH"
    if bias >= 15:
        return "BULLISH"
    if bias <= -45:
        return "STRONG BEARISH"
    if bias <= -15:
        return "BEARISH"
    return "NEUTRAL"


def _refresh() -> dict:
    """Pull every feed, score it, and build the aggregate research payload."""
    headlines: list[dict] = []
    cat_scores: dict = {}
    seen: set = set()

    for cat, url in _FEEDS.items():
        cat_total, cat_n = 0, 0
        try:
            for it in _fetch_feed(url):
                key = it["title"].lower()[:90]
                if key in seen:
                    continue
                seen.add(key)
                s = _score_text(it["title"])
                cat_total += s
                cat_n += 1
                headlines.append({**it, "cat": cat, "score": s})
        except Exception:
            # feed unavailable / rate-limited — skip, keep going
            pass
        cat_scores[cat] = {
            "score": cat_total,
            "count": cat_n,
            "bias": max(-100, min(100, cat_total * 12)),
        }

    # Keep the most recent / most opinionated handful per request
    headlines.sort(key=lambda h: (abs(h["score"]), h["cat"]), reverse=True)
    headlines = headlines[:40]

    total = sum(h["score"] for h in headlines)
    n = len(headlines)
    bias = max(-100, min(100, total * 6)) if n else 0

    bull = sum(1 for h in headlines if h["score"] > 0)
    bear = sum(1 for h in headlines if h["score"] < 0)

    return {
        "bias": bias,
        "label": _label(bias),
        "headline_count": n,
        "bullish_count": bull,
        "bearish_count": bear,
        "neutral_count": n - bull - bear,
        "categories": cat_scores,
        "headlines": headlines,
        "scanned_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "disclaimer": ("Naive keyword sentiment over public news headlines. "
                       "Research/education only — not a trade signal, not advice."),
    }


def get_research(force: bool = False) -> dict:
    """Return cached research; refresh synchronously if cold/stale."""
    global _cache, _ts
    now = time.time()
    if not force and _cache and (now - _ts) < _TTL:
        return _cache
    with _lock:
        # double-check after acquiring the lock
        if not force and _cache and (time.time() - _ts) < _TTL:
            return _cache
        try:
            data = _refresh()
            _cache = data
            _ts = time.time()
        except Exception as exc:  # pragma: no cover
            if not _cache:
                _cache = {
                    "bias": 0, "label": "UNAVAILABLE", "headline_count": 0,
                    "bullish_count": 0, "bearish_count": 0, "neutral_count": 0,
                    "categories": {}, "headlines": [],
                    "scanned_at": None,
                    "disclaimer": f"News feeds unreachable ({exc}).",
                }
    return _cache


def _loop() -> None:
    while True:
        try:
            get_research(force=True)
        except Exception:
            pass
        time.sleep(_TTL)


def start_scheduler() -> None:
    """Start the hourly background refresher exactly once."""
    global _scheduler_started
    if _scheduler_started:
        return
    _scheduler_started = True
    threading.Thread(target=_loop, daemon=True, name="research-refresher").start()
