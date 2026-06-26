"""
Ablation: does a macro-regime gate improve bot1 (SMA 50/200) on GLD?

CONFIG A — strategy signal passes through only when regime() == "favorable"
CONFIG B — raw strategy signal, no regime gate (identical in every other way)

Both configs run through the same WalkForwardSplitter folds on identical data.
The question answered is: "does A beat its own twin B?"
Not "does A beat buy-and-hold" — that comparison lives in honesty_gate.

The answer is only valid after you fill in harness/regime.py with thresholds
set a-priori from mechanism. The ablation exits immediately if regime() is
not yet implemented — this is intentional.

Usage
-----
    python run_ablation.py               # GLD from data/gld_daily.csv
    python run_ablation.py --live        # download GLD from Yahoo Finance
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from bots import bot1_trend
from harness.costs import DEFAULT_COST
from harness.engine import Backtest
from harness.gate import expected_max_sharpe
from harness.macro import load_macro
from harness.real_data import load_ohlcv_csv
from harness.regime import regime as _regime_fn
from harness.splitter import WalkForwardSplitter

TRADING_DAYS = 252
N_FOLDS = 5
MIN_TRAIN_FRAC = 0.50
RISK_FREE = 0.05


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sharpe(daily_returns: pd.Series) -> float:
    rf_daily = (1 + RISK_FREE) ** (1 / TRADING_DAYS) - 1
    excess = daily_returns - rf_daily
    std = float(excess.std())
    if std == 0 or math.isnan(std):
        return float("nan")
    return float(excess.mean() / std * np.sqrt(TRADING_DAYS))


def _load_gld(live: bool) -> pd.DataFrame:
    if live:
        import yfinance as yf
        print("Downloading GLD from Yahoo Finance...")
        raw = yf.download("GLD", period="max", interval="1d",
                          progress=False, auto_adjust=True)
        if raw.empty:
            sys.exit("Yahoo Finance returned no GLD data.")
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.droplevel(1)
        df = raw[["Open", "High", "Low", "Close", "Volume"]].dropna().sort_index()
        df.index.name = "Date"
        return df
    csv = ROOT / "data" / "gld_daily.csv"
    if not csv.exists():
        sys.exit(f"GLD CSV not found at {csv}. Use --live to download.")
    return load_ohlcv_csv(csv)


def _make_gated_signal(base_fn, macro_df: pd.DataFrame):
    """
    Wrap base_fn with a regime gate.

    Calls regime() once per bar using the pre-lagged macro_df values.
    Passes the base signal through when regime() == "favorable", else 0.0.

    Propagates NotImplementedError if regime() is not yet filled in.
    """
    def _gated(data: pd.DataFrame) -> pd.Series:
        raw_sig = base_fn(data)
        macro = macro_df.reindex(data.index)

        def _classify(row: pd.Series) -> str:
            def _v(col: str):
                x = row.get(col, float("nan"))
                return None if (x is None or (isinstance(x, float) and math.isnan(x))) else float(x)
            return _regime_fn(
                vix=_v("vix"),
                uup=_v("uup"),
                nominal_10y=_v("nominal_10y"),
                gdx_gld_ratio=_v("gdx_gld_ratio"),
            )

        regime_labels = macro.apply(_classify, axis=1)
        favorable = regime_labels == "favorable"
        return raw_sig.where(favorable, other=0.0)

    return _gated


# ---------------------------------------------------------------------------
# Ablation runner
# ---------------------------------------------------------------------------

def run_ablation(data: pd.DataFrame, macro_df: pd.DataFrame) -> None:
    splitter = WalkForwardSplitter(n_splits=N_FOLDS, min_train_frac=MIN_TRAIN_FRAC)
    folds = splitter.split(data)

    def base_signal(d: pd.DataFrame) -> pd.Series:
        return bot1_trend.signal(d, fast=50, slow=200)

    gated_signal = _make_gated_signal(base_signal, macro_df)

    print(f"\n{'='*68}")
    print(f"  Ablation  bot1 SMA(50,200) on GLD — regime gate vs no gate")
    print(f"  Data      {data.index[0].date()} → {data.index[-1].date()}")
    print(f"            {len(data)} bars  ({len(data)/TRADING_DAYS:.1f} years)")
    print(f"  Folds     {len(folds)} × walk-forward  (min train {MIN_TRAIN_FRAC:.0%})")
    print(f"  Config A  signal × (regime == 'favorable')")
    print(f"  Config B  signal unmodified  [control]")
    print(f"{'='*68}\n")

    a_sharpes: list[float] = []
    b_sharpes: list[float] = []

    hdr = (f"  {'Fold':<5}  {'Train ends':<12}  {'Test':<22}"
           f"  {'A Sharpe':>9}  {'B Sharpe':>9}  {'Δ(A−B)':>8}")
    print(hdr)
    print(f"  {'-'*74}")

    for i, (train, test) in enumerate(folds):
        b_res = Backtest(test, base_signal,  cost_model=DEFAULT_COST, label=f"B{i}").run()
        a_res = Backtest(test, gated_signal, cost_model=DEFAULT_COST, label=f"A{i}").run()

        b_s = _sharpe(b_res.daily_returns_net)
        a_s = _sharpe(a_res.daily_returns_net)
        a_sharpes.append(a_s)
        b_sharpes.append(b_s)

        delta = (a_s - b_s) if not (math.isnan(a_s) or math.isnan(b_s)) else float("nan")
        test_rng = f"{test.index[0].date()} – {test.index[-1].date()}"
        a_str = f"{a_s:+.3f}" if not math.isnan(a_s) else "   nan"
        b_str = f"{b_s:+.3f}" if not math.isnan(b_s) else "   nan"
        d_str = f"{delta:+.3f}" if not math.isnan(delta) else "    nan"
        print(f"  {i+1:<5}  {str(train.index[-1].date()):<12}  {test_rng:<22}  {a_str:>9}  {b_str:>9}  {d_str:>8}")

    print(f"  {'-'*74}")

    # Aggregate
    valid_a = [s for s in a_sharpes if not math.isnan(s)]
    valid_b = [s for s in b_sharpes if not math.isnan(s)]
    mean_a  = float(np.mean(valid_a)) if valid_a else float("nan")
    mean_b  = float(np.mean(valid_b)) if valid_b else float("nan")
    mean_d  = (mean_a - mean_b) if not (math.isnan(mean_a) or math.isnan(mean_b)) else float("nan")

    # Deflated Sharpe: 2 configs tried → expected max under luck with N=2
    all_s = [s for s in a_sharpes + b_sharpes if not math.isnan(s)]
    s_var = float(np.var(all_s, ddof=1)) if len(all_s) > 1 else 0.0
    luck_bar = expected_max_sharpe(n_trials=2, sharpe_variance=s_var)

    print(f"\n  Mean OOS Sharpe  A (gated)   {mean_a:>+8.3f}")
    print(f"  Mean OOS Sharpe  B (control) {mean_b:>+8.3f}")
    print(f"  Mean Δ (A − B)               {mean_d:>+8.3f}")
    print()
    print(f"  Luck bar (E[max] for N=2)    {luck_bar:>8.3f}")
    print(f"  A clears luck bar?           {'YES' if (not math.isnan(mean_a) and mean_a > luck_bar) else 'no'}")
    print(f"  B clears luck bar?           {'YES' if (not math.isnan(mean_b) and mean_b > luck_bar) else 'no'}")
    print()
    print("  How to read this:")
    print("    Δ > 0 and A clears luck bar  → regime gate added signal")
    print("    Δ > 0 but A below luck bar   → gate helped but too small to distinguish from noise")
    print("    Δ ≈ 0 or Δ < 0               → gate indifferent or harmful; revisit regime() thresholds")
    print(f"{'='*68}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bot1 macro-regime ablation")
    parser.add_argument("--live", action="store_true",
                        help="Download GLD from Yahoo Finance instead of CSV")
    args = parser.parse_args()

    # Structural guard: regime() must be implemented before we do any work
    try:
        _regime_fn(vix=20.0, uup=28.0, nominal_10y=4.5, gdx_gld_ratio=0.12)
    except NotImplementedError as e:
        print(f"\n  STOP — {e}\n")
        sys.exit(1)
    except Exception:
        pass  # regime() exists; let runtime errors surface naturally

    data = _load_gld(args.live)
    print(f"GLD loaded: {len(data)} bars  "
          f"({data.index[0].date()} → {data.index[-1].date()})")

    print("Fetching macro data (^VIX, UUP, ^TNX, GDX, GLD)...")
    macro_df = load_macro(data.index)

    coverage = macro_df.notna().mean()
    print("Macro coverage (fraction of bars with data):")
    for col, frac in coverage.items():
        flag = "" if frac > 0.90 else "  ← LOW"
        print(f"  {col:<18} {frac:.1%}{flag}")

    run_ablation(data, macro_df)
