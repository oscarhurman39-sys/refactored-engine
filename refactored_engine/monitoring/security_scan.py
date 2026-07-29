"""No-network secret-pattern check for source, config, tests, and docs."""

from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


TEXT_SUFFIXES = {
    ".cfg", ".css", ".html", ".ini", ".js", ".json", ".md", ".py",
    ".toml", ".txt", ".yaml", ".yml",
}
TEXT_NAMES = {".env", ".gitignore", "Dockerfile", "requirements.txt"}
SKIP_PARTS = {".git", ".pytest_cache", ".test-temp", ".venv", "build", "dist"}
PLACEHOLDER_MARKERS = {
    "...", "changeme", "choose-a", "do-not", "do_not", "example",
    "fake", "local-secret", "manual-value", "must-not", "must_not",
    "placeholder", "test", "your-",
}


@dataclass(frozen=True)
class Finding:
    path: Path
    line: int
    rule: str


FIXED_PATTERNS = (
    ("private-key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),  # pragma: allow-secret
    ("aws-access-key", re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")),
    ("github-token", re.compile(r"\b(?:ghp|gho|ghu|ghs|github_pat)_[A-Za-z0-9_]{24,}\b")),
    ("slack-token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{20,}\b")),
    ("worldmonitor-key", re.compile(r"\bwm_[A-Za-z0-9]{24,}\b")),
    ("credential-url", re.compile(r"\bhttps?://[^\s/:]+:[^\s/@]+@")),
)
ASSIGNMENT = re.compile(
    r"(?i)(?:^|[^A-Za-z0-9])[\"']?"
    r"(api[_-]?key|password|access[_-]?token|client[_-]?secret|broker[_-]?password)"
    r"[\"']?\s*[:=]\s*[\"']([^\"']{8,})[\"']"
)


def _candidate_paths(root: Path) -> list[Path]:
    try:
        output = subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=root,
        )
        return [root / item.decode("utf-8") for item in output.split(b"\0") if item]
    except (OSError, subprocess.CalledProcessError):
        return [item for item in root.rglob("*") if item.is_file()]


def find_potential_secrets(root: Path, paths: list[Path] | None = None) -> list[Finding]:
    findings: list[Finding] = []
    for path in paths or _candidate_paths(root):
        try:
            relative = path.resolve().relative_to(root.resolve())
        except ValueError:
            continue
        if any(part in SKIP_PARTS or part.startswith(".test-temp-") for part in relative.parts):
            continue
        if path.name not in TEXT_NAMES and path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            if path.stat().st_size > 2_000_000:
                continue
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        for number, line in enumerate(lines, start=1):
            lowered = line.lower()
            if "pragma: allow-secret" in lowered:
                continue
            for rule, pattern in FIXED_PATTERNS:
                if pattern.search(line) and not any(marker in lowered for marker in PLACEHOLDER_MARKERS):
                    findings.append(Finding(relative, number, rule))
            for match in ASSIGNMENT.finditer(line):
                value = match.group(2).lower()
                if not any(marker in value for marker in PLACEHOLDER_MARKERS):
                    findings.append(Finding(relative, number, "literal-credential-assignment"))
    return sorted(set(findings), key=lambda item: (str(item.path), item.line, item.rule))


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    findings = find_potential_secrets(root)
    if not findings:
        print("Secret-pattern check passed; no credential-like literals were found.")
        return 0
    print("Secret-pattern check failed. Suspected values are intentionally hidden:", file=sys.stderr)
    for item in findings:
        print(f"- {item.path}:{item.line} ({item.rule})", file=sys.stderr)
    print("Remove the value and rotate it if it was ever real.", file=sys.stderr)
    return 1

