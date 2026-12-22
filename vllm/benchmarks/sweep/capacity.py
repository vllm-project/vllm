# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Find the highest measured request rate meeting both prompt-class budgets."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def _number(value, name: str, *, zero: bool = False) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"expected a finite number for {name}")
    if value < 0 or (not zero and value == 0):
        raise ValueError(f"invalid {name}")
    return value


def _score(row: dict, split: int, budgets: list[float], target: float, minimum: int):
    fields = ("input_lens", "ttfts", "queue_times", "errors")
    if not all(isinstance(row.get(key), list) for key in fields):
        raise ValueError("missing per-request arrays; use --save-detailed")
    total = [0, 0]
    good = [0, 0]
    errors = 0
    for length, ttft, queue, error in zip(*(row[k] for k in fields), strict=True):
        if type(length) is not int or length <= 0 or not isinstance(error, str):
            raise ValueError("invalid prompt length or error field")
        group = int(length >= split)
        total[group] += 1
        if error:
            errors += 1
            continue
        first = _number(ttft, "streaming ttft")
        delay = _number(queue, "client queue time", zero=True)
        elapsed = first + delay
        limit = budgets[group] / 1000
        if elapsed <= limit or math.isclose(elapsed, limit, rel_tol=1e-12):
            good[group] += 1

    if errors != row.get("failed") or sum(total) - errors != row.get("completed"):
        raise ValueError("error array and request counts disagree")
    if sum(total) != row.get("num_prompts"):
        raise ValueError("incomplete request sample")
    reasons = []
    result = {}
    for name, count, n in zip(("short", "long"), good, total):
        attainment = count / n if n else None
        result[name] = {"met": count, "total": n, "attainment": attainment}
        if n < minimum:
            reasons.append(f"{name}: insufficient samples")
        elif attainment is not None and attainment < target:
            reasons.append(f"{name}: below target")
    return {**result, "failed": errors, "reasons": reasons}


def analyze(
    root: Path,
    *,
    split: int,
    budgets: list[float],
    target: float,
    runs: int,
    minimum: int,
    delivery: float,
) -> dict:
    if min(split, runs, minimum) < 1 or len(budgets) != 2:
        raise ValueError("positive split, runs, sample size and two budgets required")
    for limit in budgets:
        _number(limit, "TTFT budget")
    if not (0 < target <= 1 and 0 < delivery <= 1):
        raise ValueError("attainment and delivery must be in (0, 1]")

    groups = defaultdict(dict)
    identity = None
    if any(root.rglob("SERVE-*-failure.json")):
        raise ValueError("server failed during sweep")
    for path in sorted(root.rglob("run=*.json")):
        if path.name.endswith(".failure.json"):
            raise ValueError(f"unresolved failed run: {path}")
        try:
            row = json.loads(path.read_bytes())
            if not isinstance(row, dict):
                raise ValueError("expected a run object")
            if row.get("ramp_up_strategy") or row.get("self_timed"):
                raise ValueError("requires fixed request rates")
            for field in ("completed", "failed", "num_prompts"):
                if type(row.get(field)) is not int:
                    raise ValueError(f"missing or invalid {field}")
            rate = _number(row.get("request_rate"), "request_rate")
            index = row.get("run_number")
            if type(index) is not int or not 0 <= index < runs:
                raise ValueError("unexpected run_number")
            if path.name != f"run={index}.json" or index in groups[rate]:
                raise ValueError("mismatched or duplicate run number for rate")
            result = _score(row, split, budgets, target, minimum)
            key = (
                row.get("model_id"),
                row.get("backend"),
                row.get("tokenizer_id"),
                row.get("max_concurrency"),
                row.get("burstiness"),
                row.get("series"),
                tuple(sorted(row["input_lens"])),
            )
            if not all(isinstance(key[i], str) and key[i].strip() for i in (0, 1, 5)):
                raise ValueError("include model_id, backend and --metadata series=NAME")
            if identity is not None and key != identity:
                raise ValueError("mixed configuration, series or prompt lengths")
            identity = key
            throughput = _number(row.get("request_throughput"), "throughput", zero=True)
            duration = _number(row.get("duration"), "duration")
            if not math.isclose(throughput, row["completed"] / duration, rel_tol=1e-6):
                raise ValueError("throughput inconsistent with completion count")
            if throughput < rate * delivery:
                result["reasons"].append("delivered throughput below target")
            groups[rate][index] = dict(result, run=index, throughput=throughput)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{path}: {exc}") from exc

    if identity is None:
        raise ValueError(f"no sweep run files under {root}")
    levels = []
    chosen = None
    for rate, records in sorted(groups.items()):
        missing = sorted(set(range(runs)) - records.keys())
        ok = not missing and all(not entry["reasons"] for entry in records.values())
        if ok:
            chosen = rate
        levels.append(
            {
                "request_rate": rate,
                "passed": ok,
                "missing_runs": missing,
                "runs": [records[i] for i in sorted(records)],
            }
        )
    return {
        "series": identity[5],
        "model": identity[0],
        "split_at": split,
        "ttft_ms": budgets,
        "attainment": target,
        "min_delivery": delivery,
        "min_samples": minimum,
        "expected_runs": runs,
        "highest_passing_rate": chosen,
        "levels": levels,
    }


class SweepCapacityArgs:
    parser_name = "capacity"
    parser_help = "Find measured load levels meeting short and long TTFT budgets."

    @staticmethod
    def add_cli_args(parser: argparse.ArgumentParser):
        parser.add_argument("experiment_dir", type=Path)
        parser.add_argument(
            "--split-at",
            type=int,
            required=True,
            help="Minimum input length for the long class, in tokens.",
        )
        parser.add_argument(
            "--ttft-ms",
            type=float,
            nargs=2,
            required=True,
            metavar=("SHORT", "LONG"),
            help="Include client queue time.",
        )
        parser.add_argument("--attainment", type=float, default=0.99)
        parser.add_argument(
            "--min-delivery",
            type=float,
            default=0.95,
            help="Minimum achieved/offered request rate.",
        )
        parser.add_argument(
            "--min-samples",
            type=int,
            default=100,
            help="Minimum requests per class per run.",
        )
        parser.add_argument("--runs", type=int, required=True)


def main(args: argparse.Namespace):
    try:
        result = analyze(
            args.experiment_dir,
            split=args.split_at,
            budgets=args.ttft_ms,
            target=args.attainment,
            runs=args.runs,
            minimum=args.min_samples,
            delivery=args.min_delivery,
        )
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Cannot assess capacity: {exc}") from exc
    print(json.dumps(result, indent=2, allow_nan=False))
    if result["highest_passing_rate"] is None:
        raise SystemExit(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=SweepCapacityArgs.parser_help)
    SweepCapacityArgs.add_cli_args(parser)
    main(parser.parse_args())
