# DeepSeek "Money Printer" terminal — sift notes (stored reference)

Source: user, via DeepSeek. A complete self-contained dark fintech `index.html`
(Lightweight Charts + leaderboard + PRINT + research drawer). Raw HTML lives in
the chat transcript. This file records what to KEEP and the BUGS to FIX, because
DeepSeek generated it blind to the real backend.

## KEEP (the good bits)
- **Layout bones:** top ticker bar + main(chart)/side(leaderboard) grid +
  collapsible research drawer. Clean, responsive (820px / 500px / 380px breakpoints).
- **Lightweight Charts** via CDN for the equity curve — the right charting choice.
- **Leaderboard** sorted by CAGR desc, with signal badge + verdict + PRINT button.
- **PRINT → /api/run/<id> → money-rain** canvas animation on success.
- **Polling cadence:** status 3s, quotes 5min, research 1min.
- **Connection dot + clock**, scrollbar styling, escapeHtml() helper.

## BUGS / WRONG ASSUMPTIONS (must fix — verified against app.py / research.py)
1. **Research shape wrong.** DeepSeek does `(d.categories||[]).join(', ')` and reads
   `h.sentiment` / `h.title`. Real `/api/research` returns:
   - `categories` = **dict** {name: {score}}, NOT an array.
   - `headlines[]` items have `score` (number), `source`, `cat`, `title` — NO
     `sentiment` field. Color by sign of `score`.
   - Also returns `bias` (int -100..+100) and `label`
     (STRONG BULLISH/BULLISH/NEUTRAL/BEARISH/STRONG BEARISH) — DeepSeek treats
     `bias` as a string ('bullish'/'bearish'). Wrong type.
2. **Source map scrambled.** DeepSeek maps bot4→gld_live, bot5→garch. Reality:
   bot1/2/3/5 = `gld_live`, bot4 = `garch`, bot6 = `synthetic`.
3. **Verdict CSS classes wrong.** It styles buy/sell/hold/neutral. Real verdicts:
   `promising` / `cost-fragile` / `noise` / `insufficient-sample`. Map those.
4. **Fake buy-and-hold baseline.** It linearly interpolates GLD's single daily
   change across the whole curve — misleading on a backtest equity chart. Backend
   only exposes scalar `bah_sharpe`/`bah_cagr`, not a BAH equity series. Either
   drop the baseline or add a real BAH curve to the backend first.
5. **Signal values.** `/api/signal` returns strings beyond long/flat/short — e.g.
   "75% long", "model", "unknown". Badge logic must handle these gracefully.
6. **Metrics keys.** Confirm against /api/status: `cagr, sharpe, max_drawdown,
   num_trades, win_rate, pnl_pct` (DeepSeek mostly right; max_drawdown is positive).

## VERDICT
Good shell + charting + leaderboard skeleton; ~6 real wiring bugs. Use as the
DATA layer of the synthesis, but it has zero characters — the SAMS agents
(see sams-concept-and-plan.md) are the missing half the user actually cares about.
