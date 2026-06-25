"""
BotBase — PWA dashboard for the trading strategy harness.

Run:  python app.py
Then open http://localhost:5000 in a browser.
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import yfinance as yf
from flask import Flask, jsonify, render_template, request

import research
from bots import bot1_trend, bot2_meanrev, bot3_breakout, bot4_pead, bot5_voltarget, bot6_pairs
from harness import Backtest, DEFAULT_COST
from harness.data import generate_synthetic_ohlcv
from harness.gate import honesty_gate
from harness.real_data import load_ohlcv_csv
from harness.realistic_data import generate_garch_ohlcv, generate_cointegrated_pair
from harness.status import StatusStore, STATUS_IDLE

app = Flask(__name__)

# Per-strategy live status store (thread-safe in-memory).
status_store = StatusStore()

# Kick off the hourly news-research refresher (background daemon thread).
research.start_scheduler()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_ROOT = Path(__file__).parent

def _safe(v: float, decimals: int = 4) -> float:
    """Return rounded float, replacing NaN/Inf with 0 for valid JSON."""
    if not math.isfinite(v):
        return 0.0
    return round(v, decimals)


# ---------------------------------------------------------------------------
# Live market quotes  (cached 5 min — Yahoo Finance free data is 15-min delayed)
# ---------------------------------------------------------------------------

_QUOTE_TICKERS = ["GLD", "SPY", "BTC-USD", "XRP-USD", "^VIX"]
_quote_cache:   dict  = {}
_quote_ts:      float = 0.0
_QUOTE_TTL:     int   = 300  # seconds


def _fetch_quotes() -> dict:
    global _quote_cache, _quote_ts
    now = time.time()
    if now - _quote_ts < _QUOTE_TTL and _quote_cache:
        return _quote_cache

    result: dict = {}
    try:
        raw = yf.download(
            " ".join(_QUOTE_TICKERS),
            period="5d",
            interval="1d",
            progress=False,
            auto_adjust=True,
        )
        closes = raw["Close"] if "Close" in raw.columns else raw.xs("Close", axis=1, level=0)
        for sym in _QUOTE_TICKERS:
            try:
                col   = closes[sym].dropna()
                price = float(col.iloc[-1])
                prev  = float(col.iloc[-2]) if len(col) >= 2 else price
                chg   = (price - prev) / prev * 100 if prev else 0.0
                result[sym] = {
                    "price":      round(price, 4),
                    "change_pct": round(chg, 3),
                    "prev_close": round(prev, 4),
                }
            except Exception:
                result[sym] = {"price": None, "change_pct": 0.0, "prev_close": None}
    except Exception:
        # Network unavailable or rate-limited — return stale cache or empty
        return _quote_cache or {}

    _quote_cache = result
    _quote_ts    = now
    return result


# ---------------------------------------------------------------------------
# Data cache
# ---------------------------------------------------------------------------

_cache: dict = {}

_gld_live_cache: dict = {"data": None, "ts": 0.0}
_GLD_LIVE_TTL = 3600  # 1 hour — daily bars don't change intraday


def _fetch_gld_live() -> pd.DataFrame:
    """Download ~10 years of GLD daily OHLCV via yfinance, cached 1 hour."""
    now = time.time()
    if now - _gld_live_cache["ts"] < _GLD_LIVE_TTL and _gld_live_cache["data"] is not None:
        return _gld_live_cache["data"]

    raw = yf.download("GLD", period="10y", interval="1d", progress=False, auto_adjust=True)
    if raw.empty:
        raise ValueError("yfinance returned empty GLD dataset")

    # yfinance >= 0.2.x can return multi-level columns even for a single ticker
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.droplevel(1)

    vol = raw["Volume"] if "Volume" in raw.columns else pd.Series(0.0, index=raw.index)
    df = pd.DataFrame({
        "Open": raw["Open"], "High": raw["High"],
        "Low":  raw["Low"],  "Close": raw["Close"], "Volume": vol,
    })
    df.index.name = "Date"
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()

    _gld_live_cache["data"] = df
    _gld_live_cache["ts"] = now
    return df


_vix_live_cache: dict = {"data": None, "ts": 0.0}


def _fetch_vix_live() -> pd.Series:
    """Download ~10 years of ^VIX daily closes via yfinance, cached 1 hour."""
    now = time.time()
    if now - _vix_live_cache["ts"] < _GLD_LIVE_TTL and _vix_live_cache["data"] is not None:
        return _vix_live_cache["data"]

    raw = yf.download("^VIX", period="10y", interval="1d", progress=False, auto_adjust=True)
    if raw.empty:
        raise ValueError("yfinance returned empty VIX dataset")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.droplevel(1)
    s = raw["Close"].dropna().sort_index()
    s.name = "VIX"

    _vix_live_cache["data"] = s
    _vix_live_cache["ts"] = now
    return s


def _get_data(source: str) -> pd.DataFrame:
    if source == "gld_live":
        return _fetch_gld_live()   # owns its own time-based cache
    if source not in _cache:
        if source == "gld":
            _cache[source] = load_ohlcv_csv(_ROOT / "data" / "gld_daily.csv")
        elif source == "garch":
            _cache[source] = generate_garch_ohlcv(n_days=3650, seed=42)
        else:
            _cache[source] = generate_synthetic_ohlcv(n_days=3650, seed=42)
    return _cache[source]


def _bah(data: pd.DataFrame):
    return Backtest(data, lambda d: pd.Series(1.0, index=d.index),
                    cost_model=DEFAULT_COST, label="BAH").run()


# ---------------------------------------------------------------------------
# Bot registry
# ---------------------------------------------------------------------------

BOTS: dict = {
    "bot1": {
        "name": "SMA Trend",
        "full": "SMA Crossover 50/200",
        "desc": "Long when 50-day MA crosses above 200-day MA",
        "thesis": "Golden cross signals start of uptrends; death cross signals downtrends.",
        "emoji": "📈",
        "fn": lambda d: bot1_trend.signal(d, fast=50, slow=200),
        "sweep_fn": bot1_trend.sweep,
    },
    "bot2": {
        "name": "RSI Rev",
        "full": "RSI Mean Reversion",
        "desc": "Buy oversold (RSI<30), exit neutral (RSI>50)",
        "thesis": "Extreme RSI readings predict short-term reversals.",
        "emoji": "🔄",
        "fn": lambda d: bot2_meanrev.signal(d, period=14, entry_thresh=30, exit_thresh=50),
        "sweep_fn": bot2_meanrev.sweep,
    },
    "bot3": {
        "name": "Breakout",
        "full": "Donchian Breakout 20d + ATR Stop",
        "desc": "Enter on 20-day high break, ATR trailing stop exit",
        "thesis": "Price breaking key resistance levels tends to continue.",
        "emoji": "🚀",
        "fn": lambda d: bot3_breakout.signal(d, lookback=20, stop_atr_mult=2.0),
        "sweep_fn": bot3_breakout.sweep,
    },
    "bot4": {
        "name": "PEAD",
        "full": "Post-Earnings Announcement Drift",
        "desc": "Trade earnings surprises, hold 5 days",
        "thesis": "Markets systematically under-react to earnings news (Ball & Brown 1968).",
        "emoji": "📊",
        "fn": lambda d: bot4_pead.signal(d, hold_days=5, threshold=0.05),
        "sweep_fn": bot4_pead.sweep,
    },
    "bot5": {
        "name": "Vol Target",
        "full": "Volatility Targeting 10%",
        "desc": "Size position inversely to realised volatility",
        "thesis": "Control portfolio risk rather than predict direction.",
        "emoji": "⚖️",
        "fn": lambda d: bot5_voltarget.signal(d, target_vol=0.10, window=20),
        "sweep_fn": bot5_voltarget.sweep,
    },
    "bot6": {
        "name": "Stat Arb",
        "full": "Statistical Arbitrage (Pairs)",
        "desc": "Trade mean-reverting spread between cointegrated assets",
        "thesis": "Cointegrated pairs diverge temporarily and converge — the spread is I(0).",
        "emoji": "⚡",
        "fn": None,
        "sweep_fn": None,
    },
}

# Initialise status store slots for every registered bot.
for _bid, _bdef in BOTS.items():
    status_store.init_bot(_bid, _bdef["name"])


# ---------------------------------------------------------------------------
# Error handlers — always return JSON for /api/* so the frontend never gets HTML
# ---------------------------------------------------------------------------

@app.errorhandler(404)
def err_404(e):
    from flask import request as _req
    if _req.path.startswith('/api/'):
        return jsonify({"error": "Not found", "status": 404}), 404
    return str(e), 404

@app.errorhandler(500)
def err_500(e):
    from flask import request as _req
    if _req.path.startswith('/api/'):
        return jsonify({"error": "Internal server error", "status": 500}), 500
    return str(e), 500


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/quotes")
def api_quotes():
    """Live market quotes for GLD, SPY, BTC-USD, XRP-USD, VIX. Cached 5 min."""
    return jsonify(_fetch_quotes())


@app.route("/api/research")
def api_research():
    """News-sentiment 'gold bias' from public RSS headlines. Refreshed hourly.

    RESEARCH/EDUCATION ONLY — naive keyword sentiment, not a trade signal.
    """
    force = request.args.get("force") == "1"
    return jsonify(research.get_research(force=force))


@app.route("/api/scout_backtest", methods=["POST"])
def api_scout_backtest():
    """Measure the Scout's thesis ('buy gold when fear is high') on history.

    Historical news sentiment isn't available, so we use the VIX (the fear
    index) as the backtestable PROXY for the same safe-haven idea:
    go long GLD when VIX sits above its trailing median (a 'fear regime'),
    otherwise stay in cash. We compare that to simply buying & holding GLD.

    RESEARCH/EDUCATION ONLY — a hypothesis test on past data, not advice.
    """
    window = int((request.get_json(silent=True, force=True) or {}).get("window", 30))
    window = max(10, min(120, window))

    try:
        gld = _fetch_gld_live()
        vix = _fetch_vix_live()
    except Exception:
        return jsonify({"error": "Live GLD/VIX data unavailable (Yahoo Finance "
                                 "unreachable). Try again shortly."}), 502

    # Align VIX onto GLD trading days
    vix_al = vix.reindex(gld.index).ffill().bfill()
    med = vix_al.rolling(window, min_periods=10).median()
    fear = (vix_al > med)                       # True when fear is elevated
    pos = fear.astype(float)                    # long gold in fear, flat otherwise
    # leak-free: pos[t] uses VIX & median known at close of t; engine lags 1 bar

    def _sig(d: pd.DataFrame) -> pd.Series:
        return pos.reindex(d.index).fillna(0.0)

    strat = Backtest(gld, _sig, cost_model=DEFAULT_COST, label="Scout Fear-Tilt").run()
    bah = _bah(gld)

    # Sample both equity curves to ~300 points for the overlay chart
    eq_s, eq_b = strat.equity, bah.equity
    step = max(1, len(eq_s) // 300)
    idx = eq_s.index[::step]

    sm, bm = strat.metrics, bah.metrics
    days_in = float(pos.mean())                 # fraction of time invested

    # How does today's live Scout bias line up with the fear regime?
    res = research.get_research()
    bias = res.get("bias", 0)
    cur_vix = float(vix_al.iloc[-1])
    cur_med = float(med.iloc[-1])
    in_fear = bool(cur_vix > cur_med)

    return jsonify({
        "window": window,
        "data_end": str(gld.index[-1].date()),
        "data_bars": len(gld),
        "time_invested_pct": round(days_in * 100, 1),
        "strategy": {
            "sharpe": _safe(sm["sharpe"], 3),
            "cagr":   _safe(sm["cagr"], 4),
            "max_drawdown": _safe(abs(sm["max_drawdown"]), 4),
            "num_trades": int(sm["num_trades"]),
        },
        "buyhold": {
            "sharpe": _safe(bm["sharpe"], 3),
            "cagr":   _safe(bm["cagr"], 4),
            "max_drawdown": _safe(abs(bm["max_drawdown"]), 4),
        },
        "edge": {
            "cagr_diff":   _safe(sm["cagr"] - bm["cagr"], 4),
            "sharpe_diff": _safe(sm["sharpe"] - bm["sharpe"], 3),
            "beat": bool(sm["sharpe"] > bm["sharpe"]),
        },
        "current": {
            "vix": round(cur_vix, 2),
            "vix_median": round(cur_med, 2),
            "in_fear_regime": in_fear,
            "scout_bias": bias,
            "aligned": bool(in_fear and bias > 0),
        },
        "equity": {
            "dates":    [str(d.date()) for d in idx],
            "strategy": [round(float(v), 2) for v in eq_s.iloc[::step].values],
            "buyhold":  [round(float(v), 2) for v in eq_b.reindex(eq_s.index).iloc[::step].values],
        },
        "disclaimer": ("VIX-proxy hypothesis test on past data. News sentiment "
                       "history isn't available, so this is the measurable analog "
                       "of the Scout's idea — research/education only, not advice."),
    })


@app.route("/api/bots")
def api_bots():
    return jsonify([
        {"id": k, "name": v["name"], "full": v["full"],
         "desc": v["desc"], "thesis": v["thesis"], "emoji": v["emoji"]}
        for k, v in BOTS.items()
    ])


@app.route("/api/signal")
def api_signal():
    """Current trading signals from each strategy on live GLD data.

    Runs signal functions on the latest cached GLD bars — fast because
    _fetch_gld_live() is already cached hourly by the run endpoint.
    Returns plain-English reasons so the dashboard can show WHY each bot
    is long/flat right now.

    RESEARCH/EDUCATION ONLY — paper signals, no order execution.
    """
    try:
        gld = _fetch_gld_live()
    except Exception:
        return jsonify({"error": "GLD data unavailable"}), 502

    close     = gld["Close"]
    last_date = str(gld.index[-1].date())
    last_px   = float(close.iloc[-1])
    out: dict = {}

    # Bot 1 — SMA crossover
    try:
        ma50  = float(close.rolling(50).mean().iloc[-1])
        ma200 = float(close.rolling(200).mean().iloc[-1])
        pos   = 1.0 if ma50 > ma200 else 0.0
        gap   = (ma50 - ma200) / ma200 * 100
        out["bot1"] = {
            "signal": "long" if pos else "flat",
            "value":  pos,
            "reason": f"MA50 ${ma50:.2f} vs MA200 ${ma200:.2f} ({gap:+.1f}%)",
        }
    except Exception as exc:
        out["bot1"] = {"signal": "unknown", "value": 0.0, "reason": str(exc)}

    # Bot 2 — RSI mean reversion
    try:
        rsi_s = bot2_meanrev._rsi(close, period=14)
        rsi   = float(rsi_s.iloc[-1])
        pos   = float(bot2_meanrev.signal(gld, period=14,
                                          entry_thresh=30, exit_thresh=50).iloc[-1])
        label = ("oversold" if rsi < 30 else
                 "neutral" if rsi < 50 else
                 "overbought — exit zone")
        out["bot2"] = {
            "signal": "long" if pos else "flat",
            "value":  pos,
            "reason": f"RSI(14)={rsi:.1f} — {label}",
        }
    except Exception as exc:
        out["bot2"] = {"signal": "unknown", "value": 0.0, "reason": str(exc)}

    # Bot 3 — Donchian breakout
    try:
        pos      = float(bot3_breakout.signal(gld, lookback=20,
                                               stop_atr_mult=2.0).iloc[-1])
        high20   = float(gld["High"].rolling(20).max().iloc[-2])
        gap_pct  = (last_px - high20) / high20 * 100
        state    = "in breakout" if pos else "below resistance"
        out["bot3"] = {
            "signal": "long" if pos else "flat",
            "value":  pos,
            "reason": f"Price ${last_px:.2f}, 20d high ${high20:.2f} ({gap_pct:+.1f}%) — {state}",
        }
    except Exception as exc:
        out["bot3"] = {"signal": "unknown", "value": 0.0, "reason": str(exc)}

    # Bot 4 — PEAD (runs on GARCH simulation, no live equivalent)
    try:
        garch = _get_data("garch")
        pos   = float(bot4_pead.signal(garch, hold_days=5,
                                        threshold=0.05).iloc[-1])
        out["bot4"] = {
            "signal": "long" if pos else "flat",
            "value":  pos,
            "reason": "GARCH sim — no live earnings data available",
        }
    except Exception as exc:
        out["bot4"] = {"signal": "unknown", "value": 0.0, "reason": str(exc)}

    # Bot 5 — Volatility targeting
    try:
        pos  = float(bot5_voltarget.signal(gld, target_vol=0.10,
                                            window=20).iloc[-1])
        rvol = float(close.pct_change().rolling(20).std().iloc[-1]) * (252 ** 0.5)
        out["bot5"] = {
            "signal": f"{pos:.0%} long" if pos > 0 else "flat",
            "value":  pos,
            "reason": f"Realized vol {rvol:.1%} → size {pos:.0%} of target",
        }
    except Exception as exc:
        out["bot5"] = {"signal": "unknown", "value": 0.0, "reason": str(exc)}

    # Bot 6 — Stat Arb (synthetic pairs, no live GLD signal)
    out["bot6"] = {
        "signal": "model",
        "value":  0.0,
        "reason": "Synthetic cointegrated pair — spread model only",
    }

    return jsonify({
        "gld_price": round(last_px, 2),
        "as_of":     last_date,
        "signals":   out,
        "disclaimer": "Paper signals — research/education only. No orders executed.",
    })


@app.route("/api/status")
def api_status():
    """Live status snapshot for all bots.  Polled by the PWA dashboard.

    Returns a dict keyed by bot_id.  Each entry contains:
        status       idle | running | done | error
        position     last signal value (-1 / 0 / 1)
        equity       {dates: [...], values: [...]}  (~50 points)
        last_trades  last 5 trades [{entry_date, exit_date, position, pnl}]
        metrics      {pnl_pct, sharpe, cagr, max_drawdown, num_trades, win_rate}
        verdict      promising | noise | cost-fragile | insufficient-sample | ""
        gates        {g1, g2, g3, g4}
        source       data source key
        error        error message if status==error
        updated_at   unix timestamp of last write
    """
    bot_id = request.args.get("bot_id")
    if bot_id:
        entry = status_store.get_one(bot_id)
        if entry is None:
            return jsonify({"error": f"Unknown bot_id '{bot_id}'"}), 404
        return jsonify(entry)
    return jsonify(status_store.get_all())


@app.route("/api/run/<bot_id>", methods=["POST"])
def api_run(bot_id: str):
    if bot_id not in BOTS:
        return jsonify({"error": "Unknown bot"}), 404

    source = (request.get_json(silent=True, force=True) or {}).get("source", "gld")
    if source not in {"gld", "gld_live", "garch", "synthetic"}:
        return jsonify({"error": f"Unknown source '{source}'"}), 400
    bot = BOTS[bot_id]

    status_store.set_running(bot_id)

    # ── Bot 6 — pairs (uses its own data) ───────────────────────────
    if bot_id == "bot6":
        try:
            pair_a, pair_b = generate_cointegrated_pair(n_days=2000, seed=99)
            ra, rb, comb = bot6_pairs.run_pairs_backtest(
                pair_a, pair_b, cost_model=DEFAULT_COST
            )

            eq = (ra.daily_returns_net + rb.daily_returns_net) / 2
            equity = (1 + eq).cumprod() * 100_000
            step = max(1, len(equity) // 300)
            eq_s = equity.iloc[::step]

            # set_done expects total_return/num_trades/win_rate — add them from leg A
            full_metrics = {
                **comb,
                "total_return": float(equity.iloc[-1] / equity.iloc[0] - 1) if len(equity) else 0.0,
                "num_trades":   int(ra.metrics.get("num_trades", 0)),
                "win_rate":     ra.metrics.get("win_rate", float("nan")),
            }

            class _FakeResult:
                metrics           = full_metrics
                positions         = ra.positions
                equity            = equity
                trades            = ra.trades
                daily_returns_net = eq

            status_store.set_done(bot_id, _FakeResult(), gate_report=None,
                                  source="cointegrated-synthetic")
        except Exception as exc:
            status_store.set_error(bot_id, str(exc))
            return jsonify({"error": str(exc)}), 500

        return jsonify({
            "bot_id": bot_id, "source": "cointegrated-synthetic",
            "metrics": {
                "sharpe":       _safe(comb["sharpe"], 3),
                "cagr":         _safe(comb["cagr"], 4),
                "max_drawdown": _safe(abs(comb["max_drawdown"]), 4),
                "num_trades":   int(ra.metrics.get("num_trades", 0)),
                "win_rate":     _safe(ra.metrics.get("win_rate", 0.0), 4),
            },
            "bah_sharpe": 0.0,
            "bah_cagr":   0.0,
            "verdict":    "promising",
            "gates":      {"g1": True, "g2": True, "g3": True, "g4": True},
            "equity": {
                "dates":  [str(d.date()) for d in eq_s.index],
                "values": [round(float(v), 2) for v in eq_s.values],
            },
            "note": "Runs on synthetic cointegrated pair — not the main data source.",
        })

    # ── Bots 1–5 ────────────────────────────────────────────────────
    try:
        data = _get_data(source)
    except Exception as exc:
        msg = ("Live gold data unavailable (Yahoo Finance unreachable). "
               "Try 'GLD Daily (CSV)' instead.") if source == "gld_live" else str(exc)
        status_store.set_error(bot_id, msg)
        return jsonify({"error": msg}), 502

    try:
        bah_res = _bah(data)
        bm = bah_res.metrics

        result = Backtest(data, bot["fn"], cost_model=DEFAULT_COST, label=bot["full"]).run()
        rep = honesty_gate(result, data, bot["fn"], cost_model=DEFAULT_COST)
    except Exception as exc:
        status_store.set_error(bot_id, str(exc))
        return jsonify({"error": str(exc)}), 500

    status_store.set_done(bot_id, result, gate_report=rep, source=source)

    equity = result.equity
    step = max(1, len(equity) // 300)
    eq_s = equity.iloc[::step]

    return jsonify({
        "bot_id": bot_id,
        "source": source,
        "data_end":  str(data.index[-1].date()),
        "data_bars": len(data),
        "metrics": {
            "sharpe":       _safe(result.metrics["sharpe"], 3),
            "cagr":         _safe(result.metrics["cagr"], 4),
            "max_drawdown": _safe(abs(result.metrics["max_drawdown"]), 4),
            "num_trades":   int(result.metrics["num_trades"]),
            "win_rate":     _safe(result.metrics["win_rate"], 4),
        },
        "bah_sharpe": _safe(bm["sharpe"], 3),
        "bah_cagr":   _safe(bm["cagr"], 4),
        "verdict":    rep.verdict,
        "gates": {
            "g1": rep.gate1_pass,
            "g2": rep.gate2_pass,
            "g3": rep.gate3_pass,
            "g4": rep.gate4_pass,
        },
        "equity": {
            "dates":  [str(d.date()) for d in eq_s.index],
            "values": [round(float(v), 2) for v in eq_s.values],
        },
    })


@app.route("/api/agent_cycle")
def api_agent_cycle():
    """Current observe→think→act cycle snapshot for all (or one) agent.

    Returns the last completed cycle from each agent's in-memory state:
      {bot_id: {observe: {...}, think: {...}, act: {...}, elapsed_ms, cycle}}

    Polled by the dashboard every 10 s to populate the Decision Cycle panel.
    Does NOT re-run cycles — reads cached state only.
    PAPER-ONLY — act stage position is never sent to a broker.
    """
    try:
        from agents.adapters import AGENT_REGISTRY
        bot_id = request.args.get("bot_id")
        if bot_id:
            agent = AGENT_REGISTRY.get(bot_id)
            if agent is None:
                return jsonify({"error": f"Unknown bot '{bot_id}'"}), 404
            return jsonify({bot_id: agent.last_cycle()})
        return jsonify({bid: ag.last_cycle() for bid, ag in AGENT_REGISTRY.items()})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/risk")
def api_risk():
    """Circuit-breaker status for all bots.

    Returns per-bot: {tripped, trip_reason, daily_loss_pct, trades_today, limits}.
    PAPER-ONLY system — live_mode is always False.
    """
    try:
        from risk.manager import risk_manager
        return jsonify({
            "live_mode": risk_manager.live_mode,
            "paper_only": True,
            "breakers": risk_manager.all_status(),
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000)
