from pathlib import Path

from refactored_engine.monitoring.security_scan import find_potential_secrets


def test_secret_scan_detects_realistic_key_without_retaining_its_value(tmp_path):
    source = tmp_path / "unsafe.py"
    secret = "wm_" + "A1b2C3d4" * 4
    source.write_text(
        f'WORLDMONITOR_API_KEY = "{secret}"\n', encoding="utf-8",  # pragma: allow-secret
    )

    findings = find_potential_secrets(tmp_path, [source])

    assert [item.rule for item in findings] == [
        "literal-credential-assignment", "worldmonitor-key",
    ]
    assert all(secret not in repr(item) for item in findings)


def test_secret_scan_allows_documented_placeholders(tmp_path):
    source = tmp_path / "README.md"
    source.write_text('$env:WORLDMONITOR_API_KEY = "wm_..."\n', encoding="utf-8")

    assert find_potential_secrets(tmp_path, [source]) == []


def test_secret_scan_detects_private_key_header(tmp_path):
    source = tmp_path / "key.txt"
    source.write_text("-----BEGIN PRIVATE KEY-----\n", encoding="utf-8")  # pragma: allow-secret

    findings = find_potential_secrets(tmp_path, [source])

    assert len(findings) == 1
    assert findings[0].rule == "private-key"
