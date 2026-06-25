"""
Concrete BaseAgent adapters for each of the six rule-based bots.

Each adapter wires an existing signal function into the
observe → think → act cycle.  The HF model slot in think() is left
as a RuleBasedWrapper stub — swap it for an HFTimeSeriesWrapper or
HFSentimentWrapper to add model inference without changing any other code.

PAPER-ONLY: act() sets paper_only=True; no live orders are emitted.
"""
from __future__ import annotations

import pandas as pd
from agents.base import BaseAgent
from pipeline.features import latest_snapshot


class SMAAgent(BaseAgent):
    """Bot 1 — SMA 50/200 crossover."""

    def __init__(self):
        super().__init__("bot1", "SMA Trend")

    def observe(self, data: pd.DataFrame) -> dict:
        snap = latest_snapshot(data)
        return {
            "close":  snap.get("close"),
            "ma50":   snap.get("ma50"),
            "ma200":  snap.get("ma200"),
            "ma_gap": snap.get("ma_gap_sl"),
            "rvol":   snap.get("rvol"),
        }

    def think(self, obs: dict) -> dict:
        ma50  = obs.get("ma50")  or 0
        ma200 = obs.get("ma200") or 0
        gap   = obs.get("ma_gap") or 0
        bull  = ma50 > ma200
        return {
            "signal":     "long" if bull else "flat",
            "confidence": min(abs(gap) * 10, 1.0),
            "reason":     f"MA50=${ma50:.2f} vs MA200=${ma200:.2f} ({gap:+.2%})",
        }

    def act(self, decision: dict) -> dict:
        return {
            "position":   1.0 if decision["signal"] == "long" else 0.0,
            "paper_only": True,
            "source":     "gld_live",
        }


class RSIAgent(BaseAgent):
    """Bot 2 — RSI(14) mean reversion."""

    def __init__(self):
        super().__init__("bot2", "RSI Rev")

    def observe(self, data: pd.DataFrame) -> dict:
        snap = latest_snapshot(data)
        return {"close": snap.get("close"), "rsi": snap.get("rsi"), "rvol": snap.get("rvol")}

    def think(self, obs: dict) -> dict:
        rsi = obs.get("rsi") or 50
        if rsi < 30:
            signal, conf = "long", (30 - rsi) / 30
        elif rsi > 50:
            signal, conf = "flat", (rsi - 50) / 50
        else:
            signal, conf = "long", 0.3
        return {
            "signal":     signal,
            "confidence": round(min(conf, 1.0), 4),
            "reason":     f"RSI(14)={rsi:.1f} — {'oversold' if rsi<30 else 'neutral' if rsi<50 else 'overbought'}",
        }

    def act(self, decision: dict) -> dict:
        return {
            "position":   1.0 if decision["signal"] == "long" else 0.0,
            "paper_only": True,
            "source":     "gld_live",
        }


class BreakoutAgent(BaseAgent):
    """Bot 3 — Donchian 20-day breakout."""

    def __init__(self):
        super().__init__("bot3", "Breakout")

    def observe(self, data: pd.DataFrame) -> dict:
        snap = latest_snapshot(data)
        return {
            "close":      snap.get("close"),
            "hi20":       snap.get("hi20"),
            "above_hi20": snap.get("above_hi20"),
            "atr":        snap.get("atr"),
        }

    def think(self, obs: dict) -> dict:
        broken = (obs.get("above_hi20") or 0) > 0
        hi20   = obs.get("hi20") or 0
        close  = obs.get("close") or 0
        gap    = (close - hi20) / hi20 if hi20 else 0
        return {
            "signal":     "long" if broken else "flat",
            "confidence": 0.72 if broken else 0.28,
            "reason":     f"Price ${close:.2f}, 20d high ${hi20:.2f} ({gap:+.1%}) — {'breakout' if broken else 'below resistance'}",
        }

    def act(self, decision: dict) -> dict:
        return {
            "position":   1.0 if decision["signal"] == "long" else 0.0,
            "paper_only": True,
            "source":     "gld_live",
        }


class PEADAgent(BaseAgent):
    """Bot 4 — PEAD on GARCH simulation (no live earnings feed)."""

    def __init__(self):
        super().__init__("bot4", "PEAD")

    def observe(self, data: pd.DataFrame) -> dict:
        snap = latest_snapshot(data)
        return {"close": snap.get("close"), "rvol": snap.get("rvol"), "mom5": snap.get("mom5")}

    def think(self, obs: dict) -> dict:
        mom = obs.get("mom5") or 0
        pos = mom > 0.05
        return {
            "signal":     "long" if pos else "flat",
            "confidence": min(abs(mom) * 10, 1.0),
            "reason":     "GARCH sim — no live earnings data; proxy via 5-day momentum",
        }

    def act(self, decision: dict) -> dict:
        return {
            "position":   1.0 if decision["signal"] == "long" else 0.0,
            "paper_only": True,
            "source":     "garch",
        }


class VolTargetAgent(BaseAgent):
    """Bot 5 — 10% volatility targeting."""
    TARGET_VOL = 0.10

    def __init__(self):
        super().__init__("bot5", "Vol Target")

    def observe(self, data: pd.DataFrame) -> dict:
        snap = latest_snapshot(data)
        return {"close": snap.get("close"), "rvol": snap.get("rvol")}

    def think(self, obs: dict) -> dict:
        rv  = obs.get("rvol") or self.TARGET_VOL
        pos = min(self.TARGET_VOL / max(rv, 0.001), 1.0)
        return {
            "signal":     f"{pos:.0%} long",
            "confidence": round(pos, 4),
            "reason":     f"Realized vol {rv:.1%} → size {pos:.0%} of target 10%",
        }

    def act(self, decision: dict) -> dict:
        return {
            "position":   decision["confidence"],
            "paper_only": True,
            "source":     "gld_live",
        }


class StatArbAgent(BaseAgent):
    """Bot 6 — synthetic pairs spread (model-only, no live GLD signal)."""

    def __init__(self):
        super().__init__("bot6", "Stat Arb")

    def observe(self, data: pd.DataFrame) -> dict:
        snap = latest_snapshot(data)
        return {"close": snap.get("close"), "rvol": snap.get("rvol")}

    def think(self, obs: dict) -> dict:
        return {
            "signal":     "model",
            "confidence": 0.0,
            "reason":     "Synthetic cointegrated pair — spread model only, no live GLD signal",
        }

    def act(self, decision: dict) -> dict:
        return {"position": 0.0, "paper_only": True, "source": "synthetic"}


# Registry: bot_id → agent instance (singletons)
AGENT_REGISTRY: dict[str, BaseAgent] = {
    "bot1": SMAAgent(),
    "bot2": RSIAgent(),
    "bot3": BreakoutAgent(),
    "bot4": PEADAgent(),
    "bot5": VolTargetAgent(),
    "bot6": StatArbAgent(),
}
