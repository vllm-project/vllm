# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Summarize CUDA graph compatibility JSONL evidence."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def read_events(path: Path) -> list[dict[str, Any]]:
    """Read events, tolerating only a truncated final record."""
    lines = path.read_text().splitlines()
    events = []
    for index, line in enumerate(lines):
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise
    return events


def summarize_files(paths: list[Path]) -> dict[str, Any]:
    owners: Counter[str] = Counter()
    rejection_errors: Counter[str] = Counter()
    processes = []
    totals: Counter[str] = Counter()
    for path in paths:
        events = read_events(path)
        captures = [event for event in events if event.get("event") == "capture"]
        complete = next(
            (event for event in reversed(events) if event.get("event") == "complete"),
            None,
        )
        groups = {event["group_id"] for event in captures if "group_id" in event}
        process_errors = sum("error" in event for event in captures)
        for event in captures:
            owners[event.get("owner", "unknown")] += 1
            totals["forward_update_attempts"] += event["forward_update_attempts"]
            totals["forward_update_successes"] += event["forward_update_successes"]
            totals["reverse_update_failures"] += event["reverse_update_failures"]
            rejection_errors.update(event["rejection_cuda_errors"])
        totals["captures"] += len(captures)
        totals["compatibility_groups"] += len(groups)
        totals["capture_errors"] += process_errors
        processes.append(
            {
                "captures": len(captures),
                "compatibility_groups": len(groups),
                "complete": complete is not None,
                "errors": process_errors + len(complete.get("errors", []))
                if complete
                else process_errors,
            }
        )
    return {
        "schema_version": 1,
        **totals,
        "owners": dict(sorted(owners.items())),
        "processes": processes,
        "rejection_cuda_errors": dict(sorted(rejection_errors.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(summarize_files(args.inputs), indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(result, end="")
    else:
        args.output.write_text(result)


if __name__ == "__main__":
    main()
