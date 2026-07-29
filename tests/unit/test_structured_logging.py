import json
import logging

from refactored_engine.monitoring.logging import JsonFormatter, redact


def test_nested_secrets_are_redacted():
    result = redact({
        "broker": {"password": "do-not-print"},
        "api_key": "wm_live_value", "safe": "visible",  # pragma: allow-secret
    })
    assert result["broker"]["password"] == "***REDACTED***"
    assert result["api_key"] == "***REDACTED***"
    assert result["safe"] == "visible"


def test_json_formatter_redacts_extra_fields():
    record = logging.LogRecord(
        name="test", level=logging.INFO, pathname=__file__, lineno=1,
        msg="event", args=(), exc_info=None,
    )
    record.api_key = "never-print"  # pragma: allow-secret
    record.event_type = "RISK_BLOCK"
    payload = json.loads(JsonFormatter().format(record))
    assert payload["api_key"] == "***REDACTED***"
    assert payload["event_type"] == "RISK_BLOCK"
    assert "never-print" not in json.dumps(payload)
