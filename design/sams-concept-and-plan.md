# SAMS concept (reference image) + synthesis plan

Source: user-uploaded screenshot — **AXIAL STUDIO: "The Sims for managing AI AGENTS"**,
a concept called **SAMS — Spatial Agentic Management System**. 7,304 likes.
Captured 2026-06-24. This is the TARGET AESTHETIC for the agent characters.

## What the image actually shows
A polished, **LIGHT-themed IDE** (not dark) with:
- **Left sidebar:** file explorer tree — Agents (blue/green/orange/purple/red/yellow
  -agent), Workflows (onboarding.flow, code-review.flow, deploy.flow),
  Environments (dev/staging/prod.env), Assets (.spatial files), configs (.yaml).
  Each row has M/U git-style status letters.
- **Top:** centered "Type a command or search…" command palette.
- **Main canvas:** an **isometric 3D office room**, clean white/light, soft shadows.
  Furniture labelled in-scene: Vault (Secure Storage), Whiteboard (Ideas & Planning),
  Kanban Wall (Work items · Active), Desk 01 (Active: Compute), Lounge (Idle),
  Security Gate (Access Control).
- **The agents/NPCs:** ~6 cute little **3D robot/astronaut characters** in distinct
  flat colors (blue, green, orange, purple, red, yellow). Rounded, friendly,
  glossy, "Sims"-like. Posed doing things (at desk, by whiteboard, at gate).
- **Top-right floating minimap:** "System Overview" — same room in miniature with
  colored agent dots, "6 Agents Active", zoom 100% +/-.
- **Bottom panel:** tabbed TERMINAL / OUTPUT / EVENT LOG / PROBLEMS(2). Color-coded
  per-agent log lines: `10:46:22  blue-agent  [INFO]  Loaded work items...`,
  `green-agent [SUCCESS]`, `yellow-agent [SUCCESS]`, `red-agent [IDLE]`.
- **Right detail panel:** selected agent (blue-agent) → Task: Sync work items,
  Branch: feature/kanban-sync, Status: In Progress, Progress: 68% bar.
- **Status bar:** main*, errors/warnings, Spaces:2, UTF-8, LF, YAML, "SAMS: Connected".

## How this maps onto OUR app (the synthesis)
Our six trading bots become the six colored agents in the room. The "tasks" become
their backtests/signals. Concretely:
| SAMS element        | Our app                                                    |
|---------------------|------------------------------------------------------------|
| 6 colored agents    | bot1..bot6 (SMA, RSI, Breakout, PEAD, VolTarget, StatArb)  |
| Agent task/progress | running backtest, live signal, CAGR/Sharpe                 |
| Terminal log lines  | per-bot status events (running/done/error + reason)        |
| File explorer tree  | strategies / data sources / research                       |
| Right detail panel  | selected bot's metrics + verdict + honesty gates           |
| Minimap             | optional — small room overview                             |
| Command palette     | run-a-bot / jump-to-bot search                             |
| Furniture stations  | data sources (gld_live / garch / synthetic), research desk |

## The real tension between the two references
- **DeepSeek "Money Printer"** = DARK fintech terminal, **no characters**, strong
  data layout + real charts. Good *shell + data plumbing*.
- **SAMS image** = LIGHT, cute **isometric characters** in a room. The *aesthetic
  + the NPC look* the user wants. No real data.
Final product = SAMS look & feel (characters + iso room + IDE shell) wired to the
REAL backend (the parts DeepSeek got right), replacing the current ugly 2D blobs.

## Decisions LOCKED (user, 2026-06-24)
1. **Character tech: true 3D — Three.js via CDN** (no React build step). Real
   isometric room with depth + soft shadows + glossy colored bots, closest to the
   SAMS render.
2. **Palette: light SAMS theme** (clean white IDE matching the reference image).

## STATUS: ON HOLD — do NOT code yet.
User wants to first find a better way to show exactly what they want (clearer
reference — likely more images / video / a link to the AXIAL SAMS concept).
Resume building only after that reference arrives.

## Build plan (once confirmed)
1. Replace canvas blob `BotCharacter` entirely with SAMS-style agents in an
   isometric room (chosen tech).
2. Re-skin shell as IDE: left explorer (strategies/sources/research), bottom
   color-coded terminal log fed by /api/status, right detail panel for selected bot.
3. Keep the GOOD DeepSeek bits: Lightweight Charts equity curve, leaderboard,
   PRINT button + money rain, ticker — but FIX the data-shape bugs (see
   deepseek-money-printer.html notes).
4. Preserve all backend contracts + paper-only / honesty-gate constraints.
