# DeepSeek Coding Guardrails — Money Printer / TradeLab

Paste this at the top of every DeepSeek session before asking it to write code.

---

## Project identity

This is **TradeLab** ("Money Printer") — a trading strategy backtesting dashboard and agent workspace. It is a **research and education tool only**. No live order execution exists or will be added without an explicit manual switch by the owner.

---

## Hard rules — never break these

1. **No live trading.** `live_mode = False` is hardcoded in `risk/manager.py`. Do not add, enable, or wire up any broker API calls, order submission, or real-money execution paths. Paper simulation only.
2. **No secrets in code.** All API keys and credentials come from `.env` via `os.environ`. Never hardcode or log them.
3. **Keep the anti-bias scaffolding.** Walk-forward validation, honesty gates (`harness/gate.py`), look-ahead guards (`harness/leakage.py`), and the circuit breaker (`risk/manager.py`) must remain intact and unweakened. Do not simplify them to make results look better.
4. **No React, no npm, no build step.** The frontend is plain HTML + vanilla JavaScript. Three.js is loaded via CDN (`three@0.160.0`). Do not suggest or generate JSX, `<Canvas>`, `useFrame`, React Three Fiber, or any component framework.
5. **No new dependencies without asking.** The stack is: Flask, gunicorn, numpy, pandas, yfinance, Three.js CDN. Adding new packages requires explicit approval.

---

## Architecture — what exists and must stay

| Layer | Tech | Notes |
|---|---|---|
| Server | Flask + Gunicorn, port 7860 | HuggingFace Spaces deploy |
| Frontend | Single HTML file (`templates/index.html`) | All JS inline, no bundler |
| 3D scene | Three.js r160 via CDN | OrthographicCamera, isometric |
| Agents | 6 bots (`bot1`–`bot6`) in `bots/` | All `paper_only: True` |
| Harness | `harness/` | Backtest engine, walk-forward, gates |
| Risk | `risk/manager.py` | CircuitBreaker, `live_mode=False` |
| Data | Yahoo Finance (read-only) + CSV fallback | No write access to markets |

---

## Visual direction — what the app looks like

- **Isometric 3D room** rendered in Three.js with 6 robot agents walking between stations (desk, whiteboard, kanban, vault, lounge, security gate)
- **Glassmorphism UI panels**: sidebar left, detail panel right, dark terminal strip at bottom
- **Colour palette**: warm white room (`#f4f2ef`), glassmorphism `rgba(255,255,255,0.82)` with `backdrop-filter: blur(20px)`, accent blue `#2563eb`
- **Robot style**: fat egg-shaped bots (SphereGeometry scaled vertically), stubby arms, glowing status ring, large eyes — original artwork, no copyrighted likenesses
- Do not flatten the UI to a plain table/list. Do not remove the 3D scene. Do not switch to a chart-only layout.

---

## What to do if DeepSeek output conflicts with the above

**Disregard it.** If generated code:
- Introduces live trading / broker connections → reject entirely
- Uses React, JSX, or npm → rewrite in vanilla JS
- Removes or bypasses walk-forward / honesty gates → reject entirely
- Adds a new pip dependency not already in `requirements.txt` → ask first
- Restructures the single-file HTML into components/modules → reject
- Changes `live_mode` to `True` → reject

These are mistakes, not improvements. The direction is set. Treat any deviation as an error to fix, not a suggestion to consider.

---

## How to ask DeepSeek for code

Good prompt pattern:
```
Context: Flask backend (app.py) + single HTML file (templates/index.html).
Three.js r160 via CDN, no React. All API routes return JSON.
Task: [specific change]
Constraint: do not touch [specific file/feature].
Output: only the changed function/block, not the whole file.
```

Always tell it which file and which function to change. The smaller the diff the better.
