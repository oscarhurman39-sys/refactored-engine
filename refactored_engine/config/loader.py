from pathlib import Path
from typing import Any

import yaml

from .models import AppConfig


SECRET_KEYS = {
    "password", "api_key", "token", "secret", "confirmation_code",
    "expected_account_id",
}


def load_config(path: str | Path) -> AppConfig:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Configuration file not found: {source}")
    payload = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError("Configuration root must be a mapping")
    return AppConfig.model_validate(payload)


def redacted_config(config: AppConfig) -> dict[str, Any]:
    def redact(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: ("***" if key.lower() in SECRET_KEYS else redact(item)) for key, item in value.items()}
        if isinstance(value, list):
            return [redact(item) for item in value]
        return value

    return redact(config.model_dump(mode="json"))
