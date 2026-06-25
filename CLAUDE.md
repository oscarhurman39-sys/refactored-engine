# CLAUDE.md — Money Printer / TradeLab

This file is loaded automatically by every Claude Code session. Read it before touching any code.

---

## Project identity

**Money Printer** (internal alias: TradeLab) is an isometric 3D trading dashboard where six paper-trading robot agents run backtests on historical data and display results in real time. It is a research and education tool — not a trading platform.

---

## Absolute security constraints

These rules are non-negotiable and must survive every refactor:

1. **No live order execution — ever.** `live_mode = False` is hardcoded in `app.py`. Never change it. Never add a code path that sends real orders to a broker, exchange, or paper-trading API that could be accidentally enabled.
2. **`ENABLE_LIVE_TRADING: false`** is set on every execution agent in `static/agent-roles.js`. Do not remove or flip it.
3. **Never weaken the anti-bias scaffolding.** Walk-forward validation, `honesty_gate()`, and the circuit breaker (`CircuitBreaker` in `risk/manager.py`) must stay intact. Do not tune them to make backtest results look better.
4. **Live market data is fine.** Read-only price feeds (yfinance, public APIs) are allowed. No authenticated brokerage connections.
5. **Secrets via `.env` only.** Any API key or credential goes in `.env`, which is in `.gitignore`. Never hardcode or commit secrets.
6. **Status: research / education only.** No live broker accounts, no real money, no API trading keys in this codebase.

---

## Architecture — locked decisions

Do not change these without asking the owner first:

| Layer | Technology | Notes |
|---|---|---|
| Backend | Flask 3.x + Gunicorn | Port 7860, HuggingFace Spaces |
| Frontend | Single HTML file (`templates/index.html`) | ~1600 lines, all-in-one |
| 3D engine | Three.js **r160** via CDN | Locked — do not upgrade or switch to npm |
| Build system | **None** | No React, no JSX, no Webpack, no Vite, no npm build step |
| Data | yfinance (historical) | Wrapped with 20s daemon-thread timeout |
| Camera | OrthographicCamera isometric | `position.set(10,10,10)`, `d=4.6`, `lookAt(0,0.3,-1)` |
| Styling | Glassmorphism CSS | `backdrop-filter: blur(20px) saturate(160%)`, `:root` CSS variables |
| PWA | `static/manifest.json` + `static/sw.js` | "Install App" on Android Chrome |

**Never add a new Python dependency** without confirming it's available on HuggingFace Spaces free tier and adding it to `requirements.txt`.

---

## Visual direction

The aesthetic target is a warm, professional isometric office — think SAMS-style render: clean white room, wood-tone desks, soft studio lighting. Key details:

- **Agents**: fat egg-shaped robots with emissive glow (`emissiveIntensity: 0.12`)
- **Floor**: cream `0xf0e8d8`, `roughness: 0.18`, `metalness: 0.04`
- **Walls**: `0xfaf6f0` (near-white)
- **Desks**: walnut `0x8c5c2a`
- **Lighting**: warm hemisphere `0xfff4e0 / 0xe8d8b8`, directional sun `0xffe8b0`, interior PointLight `0xffcc70` — the overhead lamp is what gives the golden "studio" look
- **UI panels**: glassmorphism, no harsh shadows, subtle blur

Do not introduce dark themes, neon palettes, flat 2D dashboards, or React component libraries.

---

## Six agent roles

Research tier produces signals; execution tier consumes them. Never merge or reorder tiers.

| ID | Name | Tier | Station | Feeds into |
|---|---|---|---|---|
| bot1 | Trend Scout | research | whiteboard | bot3, bot5 |
| bot2 | Mean Rev | research | kanban | bot4 |
| bot6 | Stat Arb | research | vault | bot4, bot5 |
| bot3 | Breakout | execution | desk_bot3 | — |
| bot4 | PEAD | execution | desk_bot4 | — |
| bot5 | Vol Target | execution | desk_bot5 | — |

Full schema: `static/agent-roles.js`. Status schema mirrors `/api/status` response and `harness/status.py _Entry`.

---

## Key files

```
app.py                        Flask backend — backtest routes, quote cache, JSON provider
templates/index.html          All frontend: Three.js scene, CSS, UI panels, AgentController
static/agent-roles.js         Agent role definitions and STATUS_SCHEMA
static/news-sentiment-engine.js  Deterministic XAU/USD macro sentiment (no live API calls)
static/manifest.json          PWA manifest
static/sw.js                  Service worker
harness/status.py             Thread-safe bot status store (_Entry, set_done, set_error)
risk/manager.py               CircuitBreaker — do not weaken
bots/bot*.py                  Individual strategy implementations
DEEPSEEK_PROMPT.md            Guardrail prompt for DeepSeek sessions
```

---

## What NOT to touch

- `live_mode = False` in `app.py`
- `ENABLE_LIVE_TRADING: false` in `static/agent-roles.js`
- `honesty_gate()` logic in any bot file
- Walk-forward split logic (in-sample / out-of-sample separation)
- `CircuitBreaker` thresholds (`daily_loss_limit: 0.05`, `max_drawdown: 0.15`)
- `_SafeJSONProvider` — it stops NaN from breaking the API
- The `scoreSingleEvent` / `timeDecay` / `getNewsSentiment` functions in the news engine (only extend `EVENT_CATALOG`, `SCORING_RULES`, `getEventSD`)

---

## Backend patterns

```python
# All yfinance calls must use the timeout wrapper
data = _timed_yf_download(ticker, start=..., end=..., _timeout=20)

# All quote cache reads/writes must hold _quote_lock
with _quote_lock:
    _quote_cache[ticker] = price

# Backtest routes return immediately; work runs in daemon thread
threading.Thread(target=_run_backtest_bg, args=(bot_id, source), daemon=True).start()
return jsonify({"status": "started"})

# JSON parsing — never use request.json
data = request.get_json(silent=True, force=True) or {}
```

---

## Frontend patterns

```javascript
// POST with JSON content-type (avoids 415)
fetch('/api/run', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ bot_id, source }),
});

// Always guard fetch responses
if (!res.ok || !res.headers.get('content-type')?.includes('application/json')) {
  throw new Error(`HTTP ${res.status}`);
}

// Fast poll while backtests running (1.2s), slow poll otherwise (3s)
_startFastPoll();  // reverts automatically when all bots reach idle/done/error
```

---

## Development workflow

- **Branch**: `claude/trading-backtest-harness-38lek2`
- Always develop on this branch; push when done
- `git push -u origin claude/trading-backtest-harness-38lek2`
- Retry push up to 4× on network failure (2s, 4s, 8s, 16s backoff)
- Do not open a PR unless the owner explicitly asks
- Do not split the frontend into multiple files or add a build step — the single-file constraint is intentional

---

## DeepSeek sessions

Use `DEEPSEEK_PROMPT.md` as the system prompt when asking DeepSeek to write code for this project. Any output from DeepSeek that contradicts the constraints above (adds live trading, introduces React/npm, changes the camera or visual direction, weakens anti-bias gates) is a model error — discard it without applying.
