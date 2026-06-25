"""
BaseAgent — abstract observe → think → act → learn cycle.

All concrete agent subclasses extend this.  The four stage methods are
called in sequence by run_cycle(); override only what you need.

PAPER-ONLY CONSTRAINT: act() must never emit live broker orders.
The paper/live switch lives in risk/manager.py → RiskManager.live_mode
and stays False until the operator flips it explicitly.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any


class BaseAgent(ABC):
    """
    Abstract trading agent.

    Lifecycle::

        obs    = agent.observe(data)      # market snapshot → feature dict
        dec    = agent.think(obs)         # features → signal/confidence
        action = agent.act(dec)           # signal → position (paper)
        agent.learn({**obs, **dec, **action})  # log for offline RL

    Or simply: agent.run_cycle(data)
    """

    def __init__(self, bot_id: str, name: str):
        self.bot_id = bot_id
        self.name   = name
        self._last_cycle: dict = {}
        self._cycle_count: int = 0

    # ── The four stages (subclasses override) ─────────────────────────────────

    @abstractmethod
    def observe(self, data: Any) -> dict:
        """Extract features from raw market data. No look-ahead."""
        ...

    @abstractmethod
    def think(self, observation: dict) -> dict:
        """
        Generate a decision from features.
        Must return at minimum: {signal: str, confidence: float, reason: str}
        signal ∈ {'long', 'flat', 'short', 'model', 'unknown'}
        """
        ...

    @abstractmethod
    def act(self, decision: dict) -> dict:
        """
        Convert decision to a paper position.
        Must return: {position: float, paper_only: True, source: str}
        position ∈ [0, 1]  (fraction of portfolio — paper only)
        """
        ...

    def learn(self, experience: dict) -> None:
        """Log cycle outcome. Default: append to JSONL experience buffer."""
        try:
            from agents.experience_buffer import ExperienceBuffer
            ExperienceBuffer.log(self.bot_id, experience)
        except Exception:
            pass  # logging failure must never crash the cycle

    # ── Orchestration ─────────────────────────────────────────────────────────

    def run_cycle(self, data: Any) -> dict:
        """Execute the full observe → think → act → learn cycle."""
        t0  = time.perf_counter()
        obs = self.observe(data)
        dec = self.think(obs)
        act = self.act(dec)
        exp = {**obs, **dec, **act,
               "bot_id": self.bot_id,
               "cycle":  self._cycle_count,
               "ts":     time.time()}
        self.learn(exp)
        elapsed = round((time.perf_counter() - t0) * 1000, 1)
        self._last_cycle = {
            "observe": obs,
            "think":   dec,
            "act":     act,
            "elapsed_ms": elapsed,
            "cycle":   self._cycle_count,
        }
        self._cycle_count += 1
        return act

    def last_cycle(self) -> dict:
        """Return the most recent completed cycle snapshot."""
        return dict(self._last_cycle)
