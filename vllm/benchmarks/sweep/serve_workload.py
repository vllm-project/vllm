# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import argparse
import math
from dataclasses import dataclass, fields
from functools import partial
from pathlib import Path
from typing import ClassVar, Literal, assert_never, get_args

import numpy as np

from vllm.benchmarks.datasets import DEFAULT_NUM_PROMPTS
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.utils.import_utils import PlaceholderModule

from .param_sweep import ParameterSweep, ParameterSweepItem
from .serve import (
    SweepServeArgs,
    _comb_is_valid,
    _get_comb_base_path,
    _load_completed_run,
    _load_completed_runs,
    _ServerResetError,
    run_comb,
    server_ctx,
    server_error_handler,
)
from .server import ServerProcess

try:
    import pandas as pd
except ImportError:
    pd = PlaceholderModule("pandas")


WorkloadVariable = Literal["request_rate", "max_concurrency"]


def _workload_metrics_valid(
    run_data: dict[str, object], *, workload_var: WorkloadVariable
) -> bool:
    metrics = ["request_throughput"]
    if workload_var == "max_concurrency":
        metrics.append("mean_e2el_ms")
    try:
        for metric in metrics:
            value = float(run_data[metric])  # type: ignore
            if not math.isfinite(value) or value < 0:
                return False
        return math.isfinite(_estimate_workload_value(run_data, workload_var))
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def _estimate_workload_value(
    run_data: dict[str, object],
    workload_var: WorkloadVariable,
):
    request_throughput = float(run_data["request_throughput"])
    if workload_var == "request_rate":
        return request_throughput
    if workload_var == "max_concurrency":
        mean_latency_ms = float(run_data["mean_e2el_ms"])
        return request_throughput * mean_latency_ms / 1000

    assert_never(workload_var)


def _estimate_workload_avg(
    runs: list[dict[str, object]],
    workload_var: WorkloadVariable,
):
    total = sum(_estimate_workload_value(run, workload_var) for run in runs)
    return total / len(runs)


def _get_dataset_size(bench_cmd: list[str], bench_comb: ParameterSweepItem) -> int:
    if "num_prompts" in bench_comb:
        return int(bench_comb["num_prompts"])  # type: ignore
    for i, arg in enumerate(bench_cmd):
        if arg == "--num-prompts" and i + 1 < len(bench_cmd):
            return int(bench_cmd[i + 1])
        if arg.startswith("--num-prompts="):
            return int(arg.split("=", 1)[1])
    return DEFAULT_NUM_PROMPTS


def _inter_workload_values(serial: int, batch: int, workload_iters: int) -> list[int]:
    values = np.linspace(serial, batch, workload_iters)[1:-1]
    return sorted(set(map(round, values)))


def _load_completed_workloads(
    serve_comb: ParameterSweepItem,
    bench_comb: ParameterSweepItem,
    bench_cmd: list[str],
    link_vars: list[tuple[str, str]],
    experiment_dir: Path,
    num_runs: int,
    workload_var: WorkloadVariable,
    workload_iters: int,
    *,
    require_complete: bool = False,
    warmup_num_prompts: int = 0,
) -> list[dict[str, object]]:
    validate_result = partial(_workload_metrics_valid, workload_var=workload_var)

    def load(bench_params: ParameterSweepItem, value: int):
        overrides = bench_params | {workload_var: value}
        if not _comb_is_valid(serve_comb, overrides, link_vars):  # ty: ignore[invalid-argument-type]
            return []
        base_path = _get_comb_base_path(
            experiment_dir,
            serve_comb,
            bench_params,
            extra_parts=("WL-", f"{workload_var}={value}"),
        )
        rows = _load_completed_runs(
            base_path,
            serve_comb,
            overrides,  # ty: ignore[invalid-argument-type]
            num_runs,
            validate_result,
        )
        if require_complete:
            if len(rows) != num_runs:
                raise ValueError("Workload results are incomplete")
            if (
                warmup_num_prompts > 0
                and _load_completed_run(
                    base_path / "warmup.json",
                    serve_comb,
                    overrides | {"num_prompts": warmup_num_prompts},  # ty: ignore[invalid-argument-type]
                    -1,
                    validate_result,
                )
                is None
            ):
                raise ValueError("Workload warmup is incomplete")
        return rows

    try:
        dataset_size = _get_dataset_size(bench_cmd, bench_comb)
    except (TypeError, ValueError, OverflowError):
        if require_complete:
            raise
        return []
    serial = load(bench_comb | {"max_concurrency": 1}, 1)  # ty: ignore[invalid-argument-type]
    batch = load(bench_comb | {"max_concurrency": dataset_size}, dataset_size)  # ty: ignore[invalid-argument-type]
    intermediate: list[dict[str, object]] = []
    if serial and batch:
        try:
            values = _inter_workload_values(
                math.ceil(_estimate_workload_avg(serial, workload_var)),
                math.floor(_estimate_workload_avg(batch, workload_var)),
                workload_iters,
            )
        except (KeyError, TypeError, ValueError, OverflowError):
            if require_complete:
                raise
            values = []
        for value in values:
            intermediate.extend(load(bench_comb, value))
    return serial + intermediate + batch


def run_comb_workload(
    server: ServerProcess | None,
    bench_cmd: list[str],
    *,
    serve_comb: ParameterSweepItem,
    bench_comb: ParameterSweepItem,
    link_vars: list[tuple[str, str]],
    experiment_dir: Path,
    num_runs: int,
    dry_run: bool,
    warmup_num_prompts: int,
    continue_on_error: bool,
    workload_var: WorkloadVariable,
    workload_value: int,
) -> list[dict[str, object]] | None:
    bench_comb_workload = bench_comb | {workload_var: workload_value}

    return run_comb(
        server,
        bench_cmd,
        serve_comb=serve_comb,
        bench_comb=bench_comb_workload,
        link_vars=link_vars,
        base_path=_get_comb_base_path(
            experiment_dir,
            serve_comb,
            bench_comb,
            extra_parts=("WL-", f"{workload_var}={workload_value}"),
        ),
        num_runs=num_runs,
        dry_run=dry_run,
        warmup_num_prompts=warmup_num_prompts,
        continue_on_error=continue_on_error,
        validate_result=partial(_workload_metrics_valid, workload_var=workload_var),
    )


def explore_comb_workloads(
    server: ServerProcess | None,
    bench_cmd: list[str],
    *,
    serve_comb: ParameterSweepItem,
    bench_comb: ParameterSweepItem,
    link_vars: list[tuple[str, str]],
    workload_var: WorkloadVariable,
    workload_iters: int,
    experiment_dir: Path,
    num_runs: int,
    dry_run: bool,
    warmup_num_prompts: int,
    continue_on_error: bool,
):
    print("[WL START]")
    print(f"Serve parameters: {serve_comb.as_text() or '(None)'}")
    print(f"Bench parameters: {bench_comb.as_text() or '(None)'}")
    print(f"Number of workload iterations: {workload_iters}")

    if workload_iters < 2:
        raise ValueError("`workload_iters` should be at least 2")

    dataset_size = _get_dataset_size(bench_cmd, bench_comb)

    print(f"Dataset size: {dataset_size}")

    serial_workload_data: list[dict[str, object]] | None = None
    batch_workload_data: list[dict[str, object]] | None = None
    inter_workloads_data: list[dict[str, object]] = []
    try:
        serial_workload_data = run_comb_workload(
            server,
            bench_cmd,
            serve_comb=serve_comb,
            bench_comb=bench_comb | {"max_concurrency": 1},  # ty: ignore[invalid-argument-type]
            link_vars=link_vars,
            experiment_dir=experiment_dir,
            num_runs=num_runs,
            dry_run=dry_run,
            warmup_num_prompts=warmup_num_prompts,
            continue_on_error=continue_on_error,
            workload_var=workload_var,
            workload_value=1,
        )
        batch_workload_data = run_comb_workload(
            server,
            bench_cmd,
            serve_comb=serve_comb,
            bench_comb=bench_comb | {"max_concurrency": dataset_size},  # ty: ignore[invalid-argument-type]
            link_vars=link_vars,
            experiment_dir=experiment_dir,
            num_runs=num_runs,
            dry_run=dry_run,
            warmup_num_prompts=warmup_num_prompts,
            continue_on_error=continue_on_error,
            workload_var=workload_var,
            workload_value=dataset_size,
        )

        if not serial_workload_data or not batch_workload_data:
            if dry_run:
                print("Omitting intermediate Workload iterations.")
            else:
                print(
                    "Unable to establish both Workload Explorer endpoints; "
                    "skipping intermediate workload levels."
                )
            print("[WL END]")
            return serial_workload_data or batch_workload_data or []

        serial_workload_value = math.ceil(
            _estimate_workload_avg(serial_workload_data, workload_var)
        )
        print(f"Serial inference: {workload_var}={serial_workload_value}")

        batch_workload_value = math.floor(
            _estimate_workload_avg(batch_workload_data, workload_var)
        )
        print(f"Batch inference: {workload_var}={batch_workload_value}")

        # Avoid duplicated runs for intermediate values if the range between
        # `serial_workload_value` and `batch_workload_value` is small
        inter_workload_values = _inter_workload_values(
            serial_workload_value, batch_workload_value, workload_iters
        )

        for inter_workload_value in inter_workload_values:
            print(f"Exploring: {workload_var}={inter_workload_value}")
            inter_workload_data = run_comb_workload(
                server,
                bench_cmd,
                serve_comb=serve_comb,
                bench_comb=bench_comb,
                link_vars=link_vars,
                experiment_dir=experiment_dir,
                num_runs=num_runs,
                dry_run=dry_run,
                warmup_num_prompts=warmup_num_prompts,
                continue_on_error=continue_on_error,
                workload_var=workload_var,
                workload_value=inter_workload_value,
            )
            if inter_workload_data is not None:
                inter_workloads_data.extend(inter_workload_data)

        print("[WL END]")

        return serial_workload_data + inter_workloads_data + batch_workload_data
    except _ServerResetError as exc:
        exc.completed_runs = (
            (serial_workload_data or [])
            + inter_workloads_data
            + exc.completed_runs
            + (batch_workload_data or [])
        )
        raise


def explore_combs_workloads(
    serve_cmd: list[str],
    bench_cmd: list[str],
    after_bench_cmd: list[str],
    *,
    show_stdout: bool,
    server_ready_timeout: int,
    serve_params: ParameterSweep,
    bench_params: ParameterSweep,
    link_vars: list[tuple[str, str]],
    workload_var: WorkloadVariable,
    workload_iters: int,
    experiment_dir: Path,
    num_runs: int,
    dry_run: bool,
    warmup_num_prompts: int,
    continue_on_error: bool,
):
    if any(bench_comb.has_param(workload_var) for bench_comb in bench_params):
        raise ValueError(
            f"You should not override `{workload_var}` in `bench_params` "
            "since it is supposed to be explored automatically."
        )

    all_data = list[dict[str, object]]()
    for serve_comb in serve_params:
        server_data: list[dict[str, object]] = []

        def completed_runs(
            serve_comb: ParameterSweepItem = serve_comb,
            *,
            require_complete: bool = False,
        ):
            return [
                row
                for bench_comb in bench_params
                for row in _load_completed_workloads(
                    serve_comb,
                    bench_comb,
                    bench_cmd,
                    link_vars,
                    experiment_dir,
                    num_runs,
                    workload_var,
                    workload_iters,
                    require_complete=require_complete,
                    warmup_num_prompts=warmup_num_prompts,
                )
            ]

        try:
            completed_runs(require_complete=True)
        except (KeyError, TypeError, ValueError, OverflowError):
            needs_server = True
        else:
            needs_server = False

        with (
            server_error_handler(
                serve_comb=serve_comb,
                experiment_dir=experiment_dir,
                continue_on_error=continue_on_error,
                all_data=server_data,
                completed_runs=completed_runs,
            ),
            server_ctx(
                serve_cmd,
                after_bench_cmd,
                show_stdout=show_stdout,
                server_ready_timeout=server_ready_timeout,
                serve_comb=serve_comb,
                bench_params=bench_params,
                experiment_dir=experiment_dir,
                dry_run=dry_run,
                num_runs=num_runs,
                warmup_num_prompts=warmup_num_prompts,
                needs_server=needs_server,
            ) as server,
        ):
            for bench_comb in bench_params:
                comb_data = explore_comb_workloads(
                    server,
                    bench_cmd,
                    serve_comb=serve_comb,
                    bench_comb=bench_comb,
                    link_vars=link_vars,
                    workload_var=workload_var,
                    workload_iters=workload_iters,
                    experiment_dir=experiment_dir,
                    num_runs=num_runs,
                    dry_run=dry_run,
                    warmup_num_prompts=warmup_num_prompts,
                    continue_on_error=continue_on_error,
                )

                if comb_data is not None:
                    server_data.extend(comb_data)
        all_data.extend(server_data)

    if dry_run:
        return None

    combined_df = pd.DataFrame.from_records(all_data)
    combined_df.to_csv(experiment_dir / "summary.csv")

    return combined_df


@dataclass
class SweepServeWorkloadArgs(SweepServeArgs):
    workload_var: WorkloadVariable
    workload_iters: int

    parser_name: ClassVar[str] = "serve_workload"
    parser_help: ClassVar[str] = (
        "Explore the latency-throughput tradeoff for different workload levels."
    )

    @classmethod
    def from_cli_args(cls, args: argparse.Namespace):
        # NOTE: Don't use super() as `from_cli_args` calls `cls()`
        base_args = SweepServeArgs.from_cli_args(args)

        return cls(
            **{f.name: getattr(base_args, f.name) for f in fields(base_args)},
            workload_var=args.workload_var,
            workload_iters=args.workload_iters,
        )

    @classmethod
    def add_cli_args(cls, parser: FlexibleArgumentParser) -> FlexibleArgumentParser:
        parser = super().add_cli_args(parser)

        workload_group = parser.add_argument_group("workload options")
        workload_group.add_argument(
            "--workload-var",
            type=str,
            choices=get_args(WorkloadVariable),
            default="request_rate",
            help="The variable to adjust in each iteration.",
        )
        workload_group.add_argument(
            "--workload-iters",
            type=int,
            default=10,
            help="Number of workload levels to explore. "
            "This includes the first two iterations used to interpolate the value of "
            "`workload_var` for remaining iterations.",
        )

        return parser


def run_main(args: SweepServeWorkloadArgs):
    experiment_dir = args.resolve_experiment_dir()

    with args.run_ctx(experiment_dir):
        return explore_combs_workloads(
            serve_cmd=args.serve_cmd,
            bench_cmd=args.bench_cmd,
            after_bench_cmd=args.after_bench_cmd,
            show_stdout=args.show_stdout,
            server_ready_timeout=args.server_ready_timeout,
            serve_params=args.serve_params,
            bench_params=args.bench_params,
            link_vars=args.link_vars,
            workload_var=args.workload_var,
            workload_iters=args.workload_iters,
            experiment_dir=experiment_dir,
            num_runs=args.num_runs,
            dry_run=args.dry_run,
            warmup_num_prompts=args.warmup_num_prompts,
            continue_on_error=args.continue_on_error,
        )


def main(args: argparse.Namespace):
    run_main(SweepServeWorkloadArgs.from_cli_args(args))


if __name__ == "__main__":
    parser = FlexibleArgumentParser(description=SweepServeWorkloadArgs.parser_help)
    SweepServeWorkloadArgs.add_cli_args(parser)

    main(parser.parse_args())
