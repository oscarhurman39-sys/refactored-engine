/**
 * NEWS SENTIMENT ENGINE
 * Deterministic, backtest-safe module for scoring macro news impact on XAU/USD.
 *
 * DESIGN RULES:
 * - No live API calls. All data is in EVENT_CATALOG (deterministic / reproducible).
 * - Honesty gate: no matching event → { score: 0, confidence: 0 }.
 * - All timestamps ISO 8601 UTC.
 * - Only modify EVENT_CATALOG, SCORING_RULES, and getEventSD().
 * - Do not touch scoreSingleEvent(), timeDecay(), or getNewsSentiment().
 */

'use strict';

// ---------------------------------------------------------------------------
// EVENT CATALOG — extend this array, never change the schema
// ---------------------------------------------------------------------------
const EVENT_CATALOG = Object.freeze([
  // FOMC decisions — higher rates = USD strong = gold typically weak
  { timestamp: "2024-01-31T19:00:00Z", event: "FOMC Rate Decision",   impact: "high",   currency: "USD", actual: 5.50, forecast: 5.50, previous: 5.50, direction: "positive" },
  { timestamp: "2024-03-20T18:00:00Z", event: "FOMC Rate Decision",   impact: "high",   currency: "USD", actual: 5.50, forecast: 5.50, previous: 5.50, direction: "positive" },
  { timestamp: "2024-05-01T18:00:00Z", event: "FOMC Rate Decision",   impact: "high",   currency: "USD", actual: 5.50, forecast: 5.50, previous: 5.50, direction: "positive" },
  { timestamp: "2024-07-31T18:00:00Z", event: "FOMC Rate Decision",   impact: "high",   currency: "USD", actual: 5.50, forecast: 5.25, previous: 5.50, direction: "positive" },
  { timestamp: "2024-09-18T18:00:00Z", event: "FOMC Rate Decision",   impact: "high",   currency: "USD", actual: 5.00, forecast: 5.25, previous: 5.50, direction: "positive" },
  { timestamp: "2024-11-07T19:00:00Z", event: "FOMC Rate Decision",   impact: "high",   currency: "USD", actual: 4.75, forecast: 4.75, previous: 5.00, direction: "positive" },
  { timestamp: "2024-12-18T19:00:00Z", event: "FOMC Rate Decision",   impact: "high",   currency: "USD", actual: 4.50, forecast: 4.50, previous: 4.75, direction: "positive" },
  // US CPI — higher inflation = hawkish Fed expectations = USD strong = gold weak (short-term)
  { timestamp: "2024-02-13T13:30:00Z", event: "CPI m/m",              impact: "high",   currency: "USD", actual: 0.3, forecast: 0.2, previous: 0.2, direction: "positive" },
  { timestamp: "2024-03-12T13:30:00Z", event: "CPI m/m",              impact: "high",   currency: "USD", actual: 0.4, forecast: 0.3, previous: 0.3, direction: "positive" },
  { timestamp: "2024-04-10T13:30:00Z", event: "CPI m/m",              impact: "high",   currency: "USD", actual: 0.4, forecast: 0.3, previous: 0.4, direction: "positive" },
  { timestamp: "2024-05-15T13:30:00Z", event: "CPI m/m",              impact: "high",   currency: "USD", actual: 0.3, forecast: 0.4, previous: 0.4, direction: "positive" },
  { timestamp: "2024-06-12T13:30:00Z", event: "CPI m/m",              impact: "high",   currency: "USD", actual: 0.0, forecast: 0.1, previous: 0.3, direction: "positive" },
  // Non-Farm Payrolls — strong jobs = USD strong = gold weak
  { timestamp: "2024-02-02T13:30:00Z", event: "Non-Farm Payrolls",    impact: "high",   currency: "USD", actual: 353, forecast: 185, previous: 333, direction: "positive" },
  { timestamp: "2024-03-08T13:30:00Z", event: "Non-Farm Payrolls",    impact: "high",   currency: "USD", actual: 275, forecast: 200, previous: 353, direction: "positive" },
  { timestamp: "2024-04-05T13:30:00Z", event: "Non-Farm Payrolls",    impact: "high",   currency: "USD", actual: 303, forecast: 214, previous: 270, direction: "positive" },
  { timestamp: "2024-05-03T13:30:00Z", event: "Non-Farm Payrolls",    impact: "high",   currency: "USD", actual: 175, forecast: 238, previous: 310, direction: "positive" },
  { timestamp: "2024-06-07T13:30:00Z", event: "Non-Farm Payrolls",    impact: "high",   currency: "USD", actual: 272, forecast: 185, previous: 165, direction: "positive" },
  // Geopolitical risk-off events — gold safe haven, direction positive for XAU
  { timestamp: "2024-04-01T00:00:00Z", event: "Geopolitical Tensions Escalate", impact: "high", currency: "XAU", actual: null, forecast: null, previous: null, direction: "positive" },
  { timestamp: "2024-10-07T00:00:00Z", event: "Middle East Escalation",          impact: "high", currency: "XAU", actual: null, forecast: null, previous: null, direction: "positive" },
  // US GDP — strong growth = USD firm, gold soft
  { timestamp: "2024-01-25T13:30:00Z", event: "GDP q/q",              impact: "medium", currency: "USD", actual: 3.3, forecast: 2.0, previous: 4.9, direction: "positive" },
  { timestamp: "2024-04-25T13:30:00Z", event: "GDP q/q",              impact: "medium", currency: "USD", actual: 1.6, forecast: 2.5, previous: 3.4, direction: "positive" },
  { timestamp: "2024-07-25T13:30:00Z", event: "GDP q/q",              impact: "medium", currency: "USD", actual: 2.8, forecast: 2.0, previous: 1.4, direction: "positive" },
]);

// ---------------------------------------------------------------------------
// SCORING RULES — tune multipliers here, not in the functions below
// ---------------------------------------------------------------------------
const SCORING_RULES = Object.freeze({
  impactWeights:       { high: 1.0, medium: 0.5, low: 0.0 },
  sdMultiplier:        0.4,
  maxSingleEventScore: 0.8,
  decayHalfLifeHours:  4,
});

// ---------------------------------------------------------------------------
// getEventSD — replace defaults with historical SD lookup if you have the data
// ---------------------------------------------------------------------------
function getEventSD(event) {
  const table = {
    "FOMC Rate Decision": 0.25,
    "CPI m/m":            0.10,
    "CPI y/y":            0.30,
    "Non-Farm Payrolls":  75,
    "Unemployment Rate":  0.20,
    "GDP q/q":            0.50,
    "Retail Sales m/m":   0.50,
  };
  for (const [key, sd] of Object.entries(table)) {
    if (event.event.includes(key)) return sd;
  }
  return 1.0;
}

// ---------------------------------------------------------------------------
// CORE — do not modify below this line
// ---------------------------------------------------------------------------

function scoreSingleEvent(event) {
  const { impactWeights, sdMultiplier, maxSingleEventScore } = SCORING_RULES;
  const weight = impactWeights[event.impact] ?? 0;
  if (weight === 0) return { score: 0, confidence: 0 };

  let rawScore = 0, confidence = 0;

  if (event.actual === null && event.forecast === null) {
    rawScore   = weight * 0.7;
    confidence = 0.5;
  } else if (event.actual !== null && event.forecast !== null) {
    const surprise   = event.actual - event.forecast;
    const sd         = getEventSD(event);
    const sdSurprise = sd !== 0 ? surprise / sd : 0;
    rawScore   = Math.tanh(sdSurprise * sdMultiplier) * weight;
    confidence = Math.min(Math.abs(sdSurprise) / 2, 1.0);
  }

  const goldScore = event.currency === "XAU"
    ? rawScore * (event.direction === "positive" ? 1 : -1)
    : rawScore * (event.direction === "positive" ? -1 : 1);

  return {
    score:      Math.max(-maxSingleEventScore, Math.min(maxSingleEventScore, goldScore)),
    confidence: confidence,
  };
}

function timeDecay(hoursElapsed) {
  if (hoursElapsed <= 0) return 1.0;
  return Math.pow(0.5, hoursElapsed / SCORING_RULES.decayHalfLifeHours);
}

function getNewsSentiment(currentTimestamp, lookbackHours = 24) {
  const now = new Date(currentTimestamp).getTime();
  let totalScore = 0, totalWeight = 0;
  const contributing = [];

  for (const event of EVENT_CATALOG) {
    const hoursElapsed = (now - new Date(event.timestamp).getTime()) / 3_600_000;
    if (hoursElapsed < 0 || hoursElapsed > lookbackHours) continue;

    const decay = timeDecay(hoursElapsed);
    if (decay < 0.01) continue;

    const { score, confidence } = scoreSingleEvent(event);
    if (confidence === 0) continue;

    totalScore  += score * decay * confidence;
    totalWeight += Math.abs(confidence * decay);
    contributing.push({
      event:        event.event,
      timestamp:    event.timestamp,
      hoursElapsed: Math.round(hoursElapsed * 100) / 100,
      decay:        Math.round(decay * 1000) / 1000,
      score:        Math.round(score * 1000) / 1000,
      confidence:   Math.round(confidence * 1000) / 1000,
    });
  }

  const aggregated = totalWeight > 0 ? totalScore / totalWeight : 0;
  const overallConf = contributing.length > 0
    ? Math.min(totalWeight / contributing.length, 1.0) : 0;

  return {
    score:      Math.round(aggregated * 1000) / 1000,
    confidence: Math.round(overallConf * 1000) / 1000,
    events:     contributing,
  };
}

// Attach to global scope for browser use
if (typeof window !== 'undefined') {
  window.getNewsSentiment = getNewsSentiment;
  window.NEWS_EVENT_CATALOG = EVENT_CATALOG;
  window.NEWS_SCORING_RULES = SCORING_RULES;
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { getNewsSentiment, EVENT_CATALOG, SCORING_RULES, scoreSingleEvent, timeDecay };
}
