# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Run generated parallel-layout candidates in independent CLI invocations."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _complete(directory: Path, num_runs: int) -> bool:
    # Recipes generates one benchmark workload per server candidate.
    summaries = list(directory.rglob("summary.json"))
    if len(summaries) != 1:
        return False
    try:
        rows = _read_json(summaries[0])
        return (
            isinstance(rows, list)
            and len(rows) == num_runs
            and all(isinstance(row, dict) for row in rows)
            and {row.get("run_number") for row in rows} == set(range(num_runs))
        )
    except (OSError, ValueError, TypeError):
        return False


def _archive(directory: Path, archive_root: Path) -> Path | None:
    if not directory.exists():
        return None
    archive_root.mkdir(parents=True, exist_ok=True)
    target = archive_root / f"{directory.name}-{uuid4().hex[:12]}"
    shutil.move(str(directory), str(target))
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--serve-params", required=True, type=Path)
    parser.add_argument("--bench-params", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--num-runs", type=int, default=3)
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args, forwarded = parser.parse_known_args()
    if args.num_runs < 1:
        parser.error("--num-runs must be positive")
    candidates = _read_json(args.serve_params)
    workloads = _read_json(args.bench_params)
    if (
        not isinstance(candidates, list)
        or not candidates
        or not all(isinstance(item, dict) for item in candidates)
    ):
        parser.error("Expected a nonempty list of generated server candidates")
    if not isinstance(workloads, list) or len(workloads) != 1:
        parser.error("Expected one generated benchmark workload")

    root = args.output_dir / args.experiment_name
    archive_root = root.with_name(root.name + "-failed")
    manifest_path = root / "candidate-plan.json"
    # Reject incompatible resumes instead of mixing different workloads or
    # serve commands. Diagnostic flags and timeouts are also kept consistent.
    manifest = {
        "candidates": candidates,
        "workloads": workloads,
        "num_runs": args.num_runs,
        "forwarded_args": forwarded,
    }
    if not args.dry_run:
        if args.resume:
            if not manifest_path.is_file() or _read_json(manifest_path) != manifest:
                parser.error("Resume requires the same isolated candidate plan")
        else:
            root.mkdir(parents=True, exist_ok=False)
            _write_json(manifest_path, manifest)

    completed = 0
    # The installed CLI may not support --continue-on-error, or may only
    # catch benchmark failures. Deliberately run each candidate strictly;
    # this wrapper, not the CLI, owns failure isolation.
    with tempfile.TemporaryDirectory(prefix="recipes-candidates-") as temp:
        params = Path(temp) / "serve.json"
        command_root = Path(temp) / "dry-run" if args.dry_run else root
        for index, candidate in enumerate(candidates):
            name = f"candidate-{index:04d}"
            directory = root / name
            if args.resume and not args.dry_run:
                if (directory / "candidate-complete.json").is_file() and _complete(
                    directory, args.num_runs
                ):
                    completed += 1
                    print(f"[REUSE CANDIDATE] {name}: {candidate}", flush=True)
                    continue
                _archive(directory, archive_root)
            _write_json(params, [candidate])
            command = [
                "vllm",
                "bench",
                "sweep",
                "serve",
                "--serve-params",
                str(params),
                "--bench-params",
                str(args.bench_params.resolve()),
                "--output-dir",
                str(command_root.resolve()),
                "--experiment-name",
                name,
                "--num-runs",
                str(args.num_runs),
                *forwarded,
            ]
            if args.dry_run:
                command.append("--dry-run")
            print(f"[BEGIN CANDIDATE] {name}: {candidate}", flush=True)
            result = subprocess.run(command, check=False)
            if result.returncode < 0 or result.returncode in (130, 143):
                return (
                    128 - result.returncode
                    if result.returncode < 0
                    else result.returncode
                )
            if args.dry_run:
                if result.returncode:
                    return result.returncode
                continue
            if result.returncode == 0 and _complete(directory, args.num_runs):
                _write_json(directory / "candidate-complete.json", candidate)
                completed += 1
                print(f"[COMPLETED CANDIDATE] {name}", flush=True)
                continue

            # Keep incomplete measurements for diagnosis outside the tree
            # consumed by the recommendation scripts. Never rank a partial run.
            archived = _archive(directory, archive_root)
            failure = {
                "candidate": name,
                "serve_overrides": candidate,
                "returncode": result.returncode,
                "error": (
                    "Benchmark CLI failed"
                    if result.returncode
                    else "Missing or incomplete measured repetitions"
                ),
                "archived_results": str(archived) if archived else None,
            }
            failures = root / "candidate-failures"
            failures.mkdir(exist_ok=True)
            _write_json(failures / f"{name}-{uuid4().hex[:12]}.json", failure)
            print(f"[FAILED CANDIDATE] {failure}", flush=True)

    if args.dry_run:
        return 0
    print(f"Completed {completed}/{len(candidates)} candidates", flush=True)
    return 0 if completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
