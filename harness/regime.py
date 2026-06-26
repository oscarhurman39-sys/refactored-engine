"""
Regime classification for the macro-regime ablation (bot1 / SMA trend).

regime() is a PURE FUNCTION: same inputs always produce the same output,
no side effects, no state, no data access. It maps four point-in-time macro
scalars to a string label that the ablation runner uses as a gate.

THE BODY IS INTENTIONALLY UNIMPLEMENTED.
Fill it in from first principles (mechanism) before running run_ablation.py.
Do NOT tune the thresholds by looking at backtest output — that defeats
the purpose of the ablation and invalidates the walk-forward result.

Inputs (all from the PREVIOUS session's close — already lagged by macro.py):
    vix           float | None   VIX level (^VIX)
    uup           float | None   USD proxy: UUP ETF or DX-Y.NYB
    nominal_10y   float | None   10-year nominal Treasury yield (^TNX)
                                 This is NOMINAL, not real. Do not call it
                                 "real rates" anywhere.
    gdx_gld_ratio float | None   GDX close / GLD close

Convention
----------
Return "favorable" to allow the strategy signal through unchanged.
Return anything else to gate the signal to flat (0).
Choose whatever label names make the logic readable to you.

Example skeleton (fill in the blanks — do not interpret as defaults):
    if vix is None:
        return "unknown"          # missing data → stay flat
    if <your condition here>:
        return "favorable"
    return "unfavorable"
"""

from __future__ import annotations

from typing import Optional


def regime(
    vix: Optional[float],
    uup: Optional[float],
    nominal_10y: Optional[float],
    gdx_gld_ratio: Optional[float],
) -> str:
    # ----------------------------------------------------------------
    # FILL THIS IN BEFORE RUNNING THE ABLATION.
    #
    # Set thresholds from mechanism — what conditions make a
    # trend-following strategy on gold more or less likely to work?
    # Think about:
    #   - VIX: does elevated fear help or hurt a GLD trend?
    #   - UUP/DXY: gold priced in USD, so dollar direction matters
    #   - nominal_10y: rate regime context (rising/falling trend)
    #   - gdx_gld_ratio: are miners confirming or diverging from spot?
    #
    # Do NOT run the ablation first and then set thresholds to match
    # what made the backtest look good. That's the exact bias this
    # experiment is designed to guard against.
    # ----------------------------------------------------------------
    raise NotImplementedError(
        "regime() has no thresholds yet. "
        "Fill in harness/regime.py from mechanism before running run_ablation.py."
    )
