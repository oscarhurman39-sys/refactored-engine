"""Command wrapper for the packaged no-network secret-pattern check."""

from refactored_engine.monitoring.security_scan import main


if __name__ == "__main__":
    raise SystemExit(main())
