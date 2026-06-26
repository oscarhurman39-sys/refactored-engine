"""
integrations/ — broker & exchange adapters for TradeLab.

All adapters in this package are READ-ONLY data sources or DISABLED stubs.
No adapter in this package ever sends a live or paper order without an
explicit, multi-step opt-in process documented in each module.

HARD RULES (same as CLAUDE.md):
  - live_mode is ALWAYS False unless a user explicitly flips it after reading
    the safety checklist in alpaca_paper.py.
  - Never import or call any order-submission function from app.py or the harness.
  - API keys come from .env only (python-dotenv).  Never hardcode.
"""
