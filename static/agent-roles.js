/**
 * AGENT ROLES — Money Printer / TradeLab
 * ---------------------------------------
 * Defines the 6 trading agent roles and their communication schema.
 * Research agents feed signal context to execution agents.
 * No live orders — paper simulation only. ENABLE_LIVE_TRADING = false.
 *
 * Claude can extend AGENT_ROLES entries and STATUS_SCHEMA.
 * Do not change the role split (research vs execution) without updating
 * the risk manager logic in risk/manager.py accordingly.
 */

'use strict';

const AGENT_ROLES = Object.freeze({

  // ── RESEARCH TIER — observe market, produce signals ────────────────────────

  bot1: {
    id:          'bot1',
    name:        'Trend Scout',
    tier:        'research',
    station:     'whiteboard',
    color:       '#3b82f6',
    description: 'SMA crossover trend detection on GLD daily bars',
    outputs:     ['trend_signal', 'ma50', 'ma200', 'gap_pct'],
    feeds_into:  ['bot3', 'bot5'],
  },

  bot2: {
    id:          'bot2',
    name:        'Mean Rev',
    tier:        'research',
    station:     'kanban',
    color:       '#22c55e',
    description: 'Bollinger Band mean-reversion signal generator',
    outputs:     ['reversion_signal', 'z_score', 'band_width'],
    feeds_into:  ['bot4'],
  },

  bot6: {
    id:          'bot6',
    name:        'Stat Arb',
    tier:        'research',
    station:     'vault',
    color:       '#eab308',
    description: 'Cointegrated pairs spread z-score monitor',
    outputs:     ['spread_zscore', 'hedge_ratio', 'pair_signal'],
    feeds_into:  ['bot4', 'bot5'],
  },

  // ── EXECUTION TIER — size, risk-check, paper-trade ────────────────────────

  bot3: {
    id:          'bot3',
    name:        'Breakout',
    tier:        'execution',
    station:     'desk_bot3',
    color:       '#f97316',
    description: 'Donchian 20-day breakout with ATR trailing stop',
    inputs:      ['trend_signal'],
    risk_checks: ['circuit_breaker', 'daily_loss_limit', 'max_trades'],
    ENABLE_LIVE_TRADING: false,
  },

  bot4: {
    id:          'bot4',
    name:        'PEAD',
    tier:        'execution',
    station:     'desk_bot4',
    color:       '#ef4444',
    description: 'Post-earnings announcement drift, 5-day hold',
    inputs:      ['reversion_signal', 'spread_zscore'],
    risk_checks: ['circuit_breaker', 'daily_loss_limit', 'max_trades'],
    ENABLE_LIVE_TRADING: false,
  },

  bot5: {
    id:          'bot5',
    name:        'Vol Target',
    tier:        'execution',
    station:     'desk_bot5',
    color:       '#a855f7',
    description: 'Volatility-targeting position sizer (10% ann. vol target)',
    inputs:      ['trend_signal', 'pair_signal'],
    risk_checks: ['circuit_breaker', 'daily_loss_limit'],
    ENABLE_LIVE_TRADING: false,
  },

});

/**
 * STATUS_SCHEMA — the message format agents publish to the dashboard.
 * fetchStatus() at /api/status returns an array of these per bot.
 * Claude: add fields here and mirror them in harness/status.py _Entry.
 */
const STATUS_SCHEMA = Object.freeze({
  bot_id:      'string',   // e.g. "bot1"
  status:      'enum',     // "idle" | "running" | "done" | "error"
  tier:        'string',   // "research" | "execution"
  position:    'number',   // last signal: -1 / 0 / 1
  equity:      { dates: 'string[]', values: 'number[]' },
  last_trades: [{
    entry_date: 'string',
    exit_date:  'string',
    position:   'number',
    pnl:        'number',
  }],
  metrics: {
    pnl_pct:      'number',
    sharpe:       'number',
    cagr:         'number',
    max_drawdown: 'number',
    num_trades:   'number',
    win_rate:     'number',
  },
  verdict:    'string',    // "promising" | "noise" | "cost-fragile" | "insufficient-sample"
  gates:      { g1: 'boolean', g2: 'boolean', g3: 'boolean', g4: 'boolean' },
  source:     'string',    // data source used
  error:      'string',
  updated_at: 'number',    // unix timestamp
});

if (typeof window !== 'undefined') {
  window.AGENT_ROLES   = AGENT_ROLES;
  window.STATUS_SCHEMA = STATUS_SCHEMA;
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { AGENT_ROLES, STATUS_SCHEMA };
}
