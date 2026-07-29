"""Collect immutable WorldMonitor evidence for a research agent.

This command stores raw evidence only. An agent may later turn that evidence
into a ResearchSignal, which remains subject to the deterministic risk gate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from worldmonitor_research import WorldMonitorResearchClient


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", action="append", required=True,
                        help="MCP tool name; repeat for multiple snapshots")
    parser.add_argument("--arguments", default="{}",
                        help="JSON arguments applied to each requested tool")
    parser.add_argument("--output", default="data/worldmonitor_evidence.json")
    args = parser.parse_args()

    arguments = json.loads(args.arguments)
    if not isinstance(arguments, dict):
        raise ValueError("--arguments must be a JSON object")
    client = WorldMonitorResearchClient()
    requests = [{"tool": tool, "arguments": arguments} for tool in args.tool]
    evidence = client.collect_evidence(requests)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps([item.__dict__ for item in evidence], indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"Saved {len(evidence)} immutable evidence snapshot(s) to {output}")


if __name__ == "__main__":
    main()

