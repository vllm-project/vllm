# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Utilities for the single-host Mooncake serving benchmark."""

import argparse
import importlib
import json
import math
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path
from urllib.request import urlopen

BYTES = "vllm:mooncake_bytes_transferred"
SECONDS = "vllm:mooncake_xfer_time_seconds"


def counters(snapshot):
    from prometheus_client.parser import text_string_to_metric_families

    if "error" in snapshot:
        raise ValueError(snapshot["error"])
    values = {}
    for port, endpoint in snapshot.items():
        text = endpoint["metrics"]
        for metric in text_string_to_metric_families(text):
            for sample in metric.samples:
                if sample.name in {
                    BYTES + "_sum",
                    BYTES + "_count",
                    SECONDS + "_sum",
                    SECONDS + "_count",
                }:
                    key = (port, tuple(sorted(sample.labels.items())))
                    values.setdefault(key, {})[sample.name] = sample.value
        if not any(key[0] == port for key in values):
            raise ValueError(f"no Mooncake metrics on port {port}")
    for series in values.values():
        if len(series) != 4 or series[BYTES + "_count"] != series[SECONDS + "_count"]:
            raise ValueError("incomplete transfer histograms")
    return values


def snapshot(ports):
    # A completed client response can precede publication of worker stats.
    # Wait for quiescent counters on our dedicated transfer endpoints.
    previous = None
    stable_since = time.monotonic()
    deadline = stable_since + 30
    while time.monotonic() < deadline:
        result = {}
        for port in ports:
            url = f"http://127.0.0.1:{port}/metrics"
            with urlopen(url, timeout=5) as response:
                lines = response.read().decode().splitlines()
            result[str(port)] = {
                "url": url,
                "timestamp": time.time(),
                "metrics": "\n".join(
                    line for line in lines if line.startswith((BYTES, SECONDS))
                ),
            }
        current = counters(result)
        if previous != current:
            previous = current
            stable_since = time.monotonic()
        elif time.monotonic() - stable_since >= 2:
            return result
        time.sleep(0.5)
    raise ValueError("transfer counters did not settle")


def bandwidth(before, after):
    first, last = counters(before), counters(after)
    if first.keys() != last.keys():
        raise ValueError("transfer metric series changed during benchmark")
    total_bytes = total_seconds = 0.0
    for key, start in first.items():
        delta = {name: last[key][name] - value for name, value in start.items()}
        if any(not math.isfinite(value) or value < 0 for value in delta.values()):
            raise ValueError("invalid or reset transfer counter")
        total_bytes += delta[BYTES + "_sum"]
        total_seconds += delta[SECONDS + "_sum"]
    if not total_seconds or not total_bytes:
        raise ValueError("no completed KV transfers in measurement window")
    return total_bytes / total_seconds / 2**20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check-library").add_argument("module")
    commands.add_parser("backend").add_argument("requested")
    result = commands.add_parser("check-result")
    result.add_argument("path", type=Path)
    result.add_argument("requests", type=int)
    for phase in ("before", "after"):
        metrics = commands.add_parser(phase)
        metrics.add_argument("directory", type=Path)
        metrics.add_argument("ports", nargs="+", type=int)
    args = parser.parse_args()

    if args.command == "check-library":
        try:
            importlib.import_module(args.module)
        except ImportError as exc:
            sys.exit(f"Cannot import {args.module}: {exc}")
        return
    if args.command == "backend":
        # The shell captures stdout. Send vLLM's import-time logs to stderr.
        with redirect_stdout(sys.stderr):
            from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer import (
                factory,
            )

            config = {"transfer_engine": args.requested} if args.requested else {}
            backend = factory.resolve_transfer_engine(config)
        print(backend)
        return
    if args.command == "check-result":
        data = json.loads(args.path.read_text())
        if data["failed"] or data["completed"] != args.requests:
            sys.exit(f"Incomplete benchmark: {args.path}")
        return

    path = args.directory / f"kv-{args.command}.json"
    try:
        data = snapshot(args.ports)
    except (OSError, ValueError) as exc:
        data = {"error": str(exc)}
    path.write_text(json.dumps(data))
    if args.command == "after":
        try:
            before = json.loads((args.directory / "kv-before.json").read_text())
            print(f"KV xfer bandwidth (MiB/s): {bandwidth(before, data):.2f}")
        except (OSError, ValueError) as exc:
            print(f"KV xfer bandwidth (MiB/s): N/A ({exc})")


if __name__ == "__main__":
    main()
