# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import argparse
import contextlib
import json
import shlex
import tempfile
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import ClassVar

from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.utils.import_utils import PlaceholderModule

from .param_sweep import ParameterSweep, ParameterSweepItem
from .server import ServerProcess
from .utils import sanitize_filename

try:
    import pandas as pd
except ImportError:
    pd = PlaceholderModule("pandas")


class _ServerResetError(RuntimeError):
    def __init__(
        self, error: Exception, completed_runs: list[dict[str, object]]
    ) -> None:
        super().__init__(str(error))
        self.error = error
        self.completed_runs = list(completed_runs)


@contextlib.contextmanager
def run_server(
    serve_cmd: list[str],
    after_bench_cmd: list[str],
    *,
    show_stdout: bool,
    serve_overrides: ParameterSweepItem,
    dry_run: bool,
    server_ready_timeout: int = 300,
):
    server_cmd = serve_overrides.apply_to_cmd(serve_cmd)

    print("[BEGIN SERVER]")
    print(f"Server overrides: {serve_overrides}")
    print(f"Server command: {server_cmd}")

    if dry_run:
        yield None
        print("[END SERVER]")
        return

    with ServerProcess(server_cmd, after_bench_cmd, show_stdout=show_stdout) as server:
        server.wait_until_ready(timeout=server_ready_timeout)
        yield server

    print("[END SERVER]")


def _update_run_data(
    run_data: dict[str, object],
    serve_overrides: ParameterSweepItem,
    bench_overrides: ParameterSweepItem,
    run_number: int,
):
    run_data["run_number"] = run_number
    run_data.update(serve_overrides)
    run_data.update(bench_overrides)

    return run_data


def _is_valid_run(
    run_data: object,
    validate_result: Callable[[dict[str, object]], bool] | None,
) -> bool:
    return (
        isinstance(run_data, dict)
        and run_data.get("completed") != 0
        and (validate_result is None or validate_result(run_data))
    )


def _load_completed_run(
    output_path: Path,
    serve_overrides: ParameterSweepItem,
    bench_overrides: ParameterSweepItem,
    run_number: int,
    validate_result: Callable[[dict[str, object]], bool] | None = None,
) -> dict[str, object] | None:
    failure_path = output_path.with_name(output_path.stem + ".failure.json")
    try:
        if failure_path.exists() or not output_path.exists():
            return None
        with output_path.open("rb") as f:
            run_data = json.load(f)
        if not _is_valid_run(run_data, validate_result):
            return None
    except (OSError, ValueError):
        return None
    return _update_run_data(run_data, serve_overrides, bench_overrides, run_number)


def _load_completed_runs(
    base_path: Path,
    serve_comb: ParameterSweepItem,
    bench_comb: ParameterSweepItem,
    num_runs: int,
    validate_result: Callable[[dict[str, object]], bool] | None = None,
) -> list[dict[str, object]]:
    return [
        run_data
        for run_number in range(num_runs)
        if (
            run_data := _load_completed_run(
                _get_comb_run_path(base_path, run_number),
                serve_comb,
                bench_comb,
                run_number,
                validate_result,
            )
        )
        is not None
    ]


@dataclass
class _CleanupState:
    succeeded: bool = False


def run_benchmark(
    server: ServerProcess | None,
    bench_cmd: list[str],
    *,
    serve_overrides: ParameterSweepItem,
    bench_overrides: ParameterSweepItem,
    run_number: int,
    output_path: Path,
    dry_run: bool,
    validate_result: Callable[[dict[str, object]], bool] | None = None,
    cleanup: _CleanupState | None = None,
):
    print("[BEGIN BENCHMARK]")
    print(f"Benchmark overrides: {bench_overrides}")
    print(f"Run Number: {run_number}")
    print(f"Output file: {output_path}")

    failure_path = output_path.with_name(output_path.stem + ".failure.json")
    completed = _load_completed_run(
        output_path, serve_overrides, bench_overrides, run_number, validate_result
    )
    if completed is not None:
        print("Found existing results.")
        print("[SKIPPED BENCHMARK]")
        return completed

    if server is None and not dry_run:
        raise ValueError(f"Cannot find completed results at {output_path}")

    if server is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    with (
        tempfile.TemporaryDirectory(dir=output_path.parent, prefix=".pending-")
        if server is not None
        else contextlib.nullcontext(str(output_path.parent))
    ) as result_dir:
        benchmark_cmd = [
            *bench_overrides.apply_to_cmd(bench_cmd),
            "--percentile-metrics",
            "ttft,tpot,itl,e2el",
            "--save-result",
            "--result-dir",
            result_dir,
            "--result-filename",
            output_path.name,
        ]
        print(f"Benchmark command: {benchmark_cmd}")
        if server is None:
            print("[END BENCHMARK]")
            return None

        server.run_subcommand(benchmark_cmd)
        server.after_bench(benchmark_cmd)
        if cleanup is not None:
            # Validation or publication can still fail after a successful reset.
            cleanup.succeeded = True

        pending_path = Path(result_dir) / output_path.name
        with pending_path.open("rb") as f:
            run_data = json.load(f)
        if not _is_valid_run(run_data, validate_result):
            raise ValueError(f"Invalid benchmark metrics at {output_path}")
        run_data = _update_run_data(
            run_data, serve_overrides, bench_overrides, run_number
        )
        with pending_path.open("w") as f:
            json.dump(run_data, f, indent=4)
        for artifact in Path(result_dir).iterdir():
            if artifact != pending_path:
                artifact.replace(output_path.parent / artifact.name)
        pending_path.replace(output_path)
        failure_path.unlink(missing_ok=True)

    print("[END BENCHMARK]")
    return run_data


def _get_comb_base_path(
    experiment_dir: Path,
    serve_comb: ParameterSweepItem,
    bench_comb: ParameterSweepItem,
    *,
    extra_parts: tuple[str, ...] = (),
):
    parts = list[str]()
    if serve_comb:
        parts.extend(("SERVE-", serve_comb.name))
    if bench_comb:
        parts.extend(("BENCH-", bench_comb.name))
    if extra_parts:
        parts.extend(extra_parts)

    return experiment_dir / sanitize_filename("-".join(parts))


def _get_comb_run_path(base_path: Path, run_number: int | None):
    if run_number is None:
        return base_path / "summary.json"

    return base_path / f"run={run_number}.json"


def _comb_needs_server(
    serve_comb: ParameterSweepItem,
    bench_combs: ParameterSweep,
    experiment_dir: Path,
    num_runs: int = 3,
    warmup_num_prompts: int = 0,
):
    for bench_comb in bench_combs:
        base_path = _get_comb_base_path(experiment_dir, serve_comb, bench_comb)
        if (
            len(_load_completed_runs(base_path, serve_comb, bench_comb, num_runs))
            < num_runs
        ):
            return True
        if (
            warmup_num_prompts > 0
            and _load_completed_run(
                base_path / "warmup.json",
                serve_comb,
                bench_comb | {"num_prompts": warmup_num_prompts},  # ty: ignore[invalid-argument-type]
                -1,
            )
            is None
        ):
            return True

    return False


def server_ctx(
    serve_cmd: list[str],
    after_bench_cmd: list[str],
    *,
    show_stdout: bool,
    serve_comb: ParameterSweepItem,
    bench_params: ParameterSweep,
    experiment_dir: Path,
    dry_run: bool,
    server_ready_timeout: int = 300,
    num_runs: int = 3,
    warmup_num_prompts: int = 0,
    needs_server: bool | None = None,
):
    if needs_server is None:
        needs_server = _comb_needs_server(
            serve_comb, bench_params, experiment_dir, num_runs, warmup_num_prompts
        )
    if not needs_server:
        return contextlib.nullcontext()

    return run_server(
        serve_cmd,
        after_bench_cmd,
        show_stdout=show_stdout,
        serve_overrides=serve_comb,
        dry_run=dry_run,
        server_ready_timeout=server_ready_timeout,
    )


def _comb_is_valid(
    serve_comb: ParameterSweepItem,
    bench_comb: ParameterSweepItem,
    link_vars: list[tuple[str, str]],
) -> bool:
    return all(
        serve_key in serve_comb
        and bench_key in bench_comb
        and serve_comb[serve_key] == bench_comb[bench_key]
        for serve_key, bench_key in link_vars
    )


def run_comb(
    server: ServerProcess | None,
    bench_cmd: list[str],
    *,
    serve_comb: ParameterSweepItem,
    bench_comb: ParameterSweepItem,
    link_vars: list[tuple[str, str]],
    base_path: Path,
    num_runs: int,
    dry_run: bool,
    warmup_num_prompts: int = 0,
    continue_on_error: bool = False,
    validate_result: Callable[[dict[str, object]], bool] | None = None,
):
    if not _comb_is_valid(serve_comb, bench_comb, link_vars):
        return None

    comb_data = list[dict[str, object]]()

    def run_benchmark_with_error_handling(
        *,
        bench_overrides: ParameterSweepItem,
        run_number: int,
        output_path: Path,
    ):
        cleanup = _CleanupState()
        try:
            return run_benchmark(
                server,
                bench_cmd,
                cleanup=cleanup,
                serve_overrides=serve_comb,
                bench_overrides=bench_overrides,
                run_number=run_number,
                output_path=output_path,
                dry_run=dry_run,
                validate_result=validate_result,
            )
        except Exception as exc:
            if not continue_on_error:
                raise
            failure_path = output_path.with_name(output_path.stem + ".failure.json")
            failure_path.parent.mkdir(parents=True, exist_ok=True)
            failure_path.write_text(
                json.dumps(
                    {
                        "run_number": run_number,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "serve_overrides": dict(serve_comb),
                        "bench_overrides": dict(bench_overrides),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            print(f"[FAILED BENCHMARK] run={run_number}: {type(exc).__name__}: {exc}")
            print(f"Failure details: {failure_path}")
            if server is not None and not cleanup.succeeded:
                try:
                    server.after_bench(bench_overrides.apply_to_cmd(bench_cmd))
                except Exception as reset_error:
                    if not server.after_bench_cmd:
                        completed = _load_completed_runs(
                            base_path, serve_comb, bench_comb, num_runs, validate_result
                        )
                        with _get_comb_run_path(base_path, run_number=None).open(
                            "w"
                        ) as f:
                            json.dump(completed, f, indent=4)
                        raise _ServerResetError(reset_error, completed) from reset_error
            return None

    if warmup_num_prompts > 0:
        warmup_overrides = bench_comb | {"num_prompts": warmup_num_prompts}
        run_benchmark_with_error_handling(
            bench_overrides=warmup_overrides,
            run_number=-1,
            output_path=base_path / "warmup.json",
        )

    for run_number in range(num_runs):
        run_data = run_benchmark_with_error_handling(
            bench_overrides=bench_comb,
            run_number=run_number,
            output_path=_get_comb_run_path(base_path, run_number),
        )
        if run_data is not None:
            comb_data.append(run_data)

    if dry_run:
        return None

    if not comb_data:
        _get_comb_run_path(base_path, run_number=None).unlink(missing_ok=True)
        print("[NO SUCCESSFUL MEASURED RUNS] leaving combination retryable")
        return []

    with _get_comb_run_path(base_path, run_number=None).open("w") as f:
        json.dump(comb_data, f, indent=4)

    return comb_data


@contextlib.contextmanager
def server_error_handler(
    *,
    serve_comb: ParameterSweepItem,
    experiment_dir: Path,
    continue_on_error: bool,
    all_data: list[dict[str, object]],
    completed_runs: Callable[[], list[dict[str, object]]] | None = None,
):
    try:
        yield
    except Exception as exc:
        if not continue_on_error:
            raise
        if completed_runs is not None:
            all_data[:] = completed_runs()
        elif isinstance(exc, _ServerResetError):
            all_data.extend(exc.completed_runs)
        if isinstance(exc, _ServerResetError):
            exc = exc.error
        failure_name = sanitize_filename(
            f"SERVE-{serve_comb.name or 'default'}-failure.json"
        )
        failure_path = experiment_dir / failure_name
        failure_path.parent.mkdir(parents=True, exist_ok=True)
        failure_path.write_text(
            json.dumps(
                {
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "serve_overrides": dict(serve_comb),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            "[FAILED SERVER COMBINATION] "
            f"{serve_comb.name or '(default)'}: "
            f"{type(exc).__name__}: {exc}"
        )
        print(f"Failure details: {failure_path}")


def run_combs(
    serve_cmd: list[str],
    bench_cmd: list[str],
    after_bench_cmd: list[str],
    *,
    show_stdout: bool,
    server_ready_timeout: int,
    serve_params: ParameterSweep,
    bench_params: ParameterSweep,
    link_vars: list[tuple[str, str]],
    experiment_dir: Path,
    num_runs: int,
    warmup_num_prompts: int,
    dry_run: bool,
    continue_on_error: bool = False,
):
    all_data = list[dict[str, object]]()
    for serve_comb in serve_params:
        server_data: list[dict[str, object]] = []

        def completed_runs(serve_comb: ParameterSweepItem = serve_comb):
            return [
                row
                for bench_comb in bench_params
                if _comb_is_valid(serve_comb, bench_comb, link_vars)
                for row in _load_completed_runs(
                    _get_comb_base_path(experiment_dir, serve_comb, bench_comb),
                    serve_comb,
                    bench_comb,
                    num_runs,
                )
            ]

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
                serve_comb=serve_comb,
                bench_params=bench_params,
                experiment_dir=experiment_dir,
                dry_run=dry_run,
                server_ready_timeout=server_ready_timeout,
                num_runs=num_runs,
                warmup_num_prompts=warmup_num_prompts,
            ) as server,
        ):
            for bench_comb in bench_params:
                base_path = _get_comb_base_path(experiment_dir, serve_comb, bench_comb)

                comb_data = run_comb(
                    server,
                    bench_cmd,
                    serve_comb=serve_comb,
                    bench_comb=bench_comb,
                    link_vars=link_vars,
                    base_path=base_path,
                    num_runs=num_runs,
                    warmup_num_prompts=warmup_num_prompts,
                    dry_run=dry_run,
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
class SweepServeArgs:
    serve_cmd: list[str]
    bench_cmd: list[str]
    after_bench_cmd: list[str]
    show_stdout: bool
    server_ready_timeout: int
    serve_params: ParameterSweep
    bench_params: ParameterSweep
    link_vars: list[tuple[str, str]]
    output_dir: Path
    experiment_name: str
    num_runs: int
    warmup_num_prompts: int
    continue_on_error: bool
    dry_run: bool
    resume: bool

    parser_name: ClassVar[str] = "serve"
    parser_help: ClassVar[str] = "Run vLLM server benchmark under multiple settings."

    @classmethod
    def from_cli_args(cls, args: argparse.Namespace):
        serve_cmd = shlex.split(args.serve_cmd)
        bench_cmd = shlex.split(args.bench_cmd)
        after_bench_cmd = (
            [] if args.after_bench_cmd is None else shlex.split(args.after_bench_cmd)
        )

        if args.serve_params:
            serve_params = ParameterSweep.read_json(args.serve_params)
        else:
            # i.e.: run serve_cmd without any modification
            serve_params = ParameterSweep.from_records([{}])

        if args.bench_params:
            bench_params = ParameterSweep.read_json(args.bench_params)
        else:
            # i.e.: run bench_cmd without any modification
            bench_params = ParameterSweep.from_records([{}])

        link_vars = cls.parse_link_vars(args.link_vars)

        if args.experiment_name:
            experiment_name = args.experiment_name
        else:
            experiment_name = datetime.now().strftime("%Y%m%d_%H%M%S")

        num_runs = args.num_runs
        if num_runs < 1:
            raise ValueError("`num_runs` should be at least 1.")
        warmup_num_prompts = args.warmup_num_prompts
        if warmup_num_prompts < 0:
            raise ValueError("`warmup_num_prompts` should be at least 0.")

        return cls(
            serve_cmd=serve_cmd,
            bench_cmd=bench_cmd,
            after_bench_cmd=after_bench_cmd,
            show_stdout=args.show_stdout,
            serve_params=serve_params,
            bench_params=bench_params,
            link_vars=link_vars,
            output_dir=Path(args.output_dir),
            experiment_name=experiment_name,
            num_runs=num_runs,
            warmup_num_prompts=warmup_num_prompts,
            continue_on_error=args.continue_on_error,
            dry_run=args.dry_run,
            resume=args.resume,
            server_ready_timeout=args.server_ready_timeout,
        )

    @classmethod
    def add_cli_args(cls, parser: FlexibleArgumentParser) -> FlexibleArgumentParser:
        parser.add_argument(
            "--serve-cmd",
            type=str,
            required=True,
            help="The command used to run the server: `vllm serve ...`",
        )
        parser.add_argument(
            "--bench-cmd",
            type=str,
            required=True,
            help="The command used to run the benchmark: `vllm bench serve ...`",
        )
        parser.add_argument(
            "--after-bench-cmd",
            type=str,
            default=None,
            help="After a benchmark run is complete, invoke this command instead of "
            "the default `ServerWrapper.clear_cache()`.",
        )
        parser.add_argument(
            "--show-stdout",
            action="store_true",
            help="If set, logs the standard output of subcommands. "
            "Useful for debugging but can be quite spammy.",
        )
        parser.add_argument(
            "--server-ready-timeout",
            type=int,
            default=300,
            help="Timeout in seconds to wait for the server to become ready.",
        )

        parser.add_argument(
            "--serve-params",
            type=str,
            default=None,
            help="Path to JSON file containing parameter combinations "
            "for the `vllm serve` command. Can be either a list of dicts or a dict "
            "where keys are benchmark names. "
            "If both `serve_params` and `bench_params` are given, "
            "this script will iterate over their Cartesian product.",
        )
        parser.add_argument(
            "--link-vars",
            type=str,
            default="",
            help=(
                "Comma-separated list of linked variables between serve and bench, "
                "e.g. max_num_seqs=max_concurrency,max_model_len=random_input_len"
            ),
        )

        parser.add_argument(
            "--bench-params",
            type=str,
            default=None,
            help="Path to JSON file containing parameter combinations "
            "for the `vllm bench serve` command. Can be either a list of dicts or "
            "a dict where keys are benchmark names. "
            "If both `serve_params` and `bench_params` are given, "
            "this script will iterate over their Cartesian product.",
        )
        parser.add_argument(
            "-o",
            "--output-dir",
            type=str,
            default="results",
            help="The main directory to which results are written.",
        )
        parser.add_argument(
            "-e",
            "--experiment-name",
            type=str,
            default=None,
            help="The name of this experiment (defaults to current timestamp). "
            "Results will be stored under `output_dir/experiment_name`.",
        )
        parser.add_argument(
            "--num-runs",
            type=int,
            default=3,
            help="Number of runs per parameter combination.",
        )
        parser.add_argument(
            "--warmup-num-prompts",
            type=int,
            default=0,
            help=(
                "Number of prompts in one unmeasured warmup run before each "
                "parameter combination. The warmup is saved as warmup.json but "
                "excluded from summary statistics."
            ),
        )
        parser.add_argument(
            "--continue-on-error",
            action="store_true",
            help=(
                "Record and skip a failed warmup or benchmark run instead of "
                "terminating the entire sweep."
            ),
        )
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="If set, prints the commands to run, "
            "then exits without executing them.",
        )
        parser.add_argument(
            "--resume",
            action="store_true",
            help="Resume a previous execution, reusing completed results and "
            "retrying missing or failed runs under `output_dir/experiment_name`.",
        )

        return parser

    @staticmethod
    def parse_link_vars(s: str) -> list[tuple[str, str]]:
        if not s:
            return []
        pairs = []
        for item in s.split(","):
            a, b = item.split("=")
            pairs.append((a.strip(), b.strip()))
        return pairs

    def resolve_experiment_dir(self) -> Path:
        experiment_dir = self.output_dir / self.experiment_name

        if self.resume:
            if not experiment_dir.exists():
                raise ValueError(f"Cannot resume from non-existent {experiment_dir=}")
        else:
            if experiment_dir.exists():
                raise ValueError(f"Cannot overwrite existing {experiment_dir=}")

        return experiment_dir

    @contextmanager
    def run_ctx(self, experiment_dir: Path):
        if self.dry_run:
            yield
            print(f"Experiment will be saved at: {experiment_dir}")
            return

        try:
            yield
            print(f"Experiment has been saved at: {experiment_dir}")
        except BaseException as exc:
            raise RuntimeError(
                "The script was terminated early. Use `--resume` "
                "to continue the script from its last checkpoint."
            ) from exc


def run_main(args: SweepServeArgs):
    experiment_dir = args.resolve_experiment_dir()

    with args.run_ctx(experiment_dir):
        return run_combs(
            serve_cmd=args.serve_cmd,
            bench_cmd=args.bench_cmd,
            link_vars=args.link_vars,
            after_bench_cmd=args.after_bench_cmd,
            show_stdout=args.show_stdout,
            server_ready_timeout=args.server_ready_timeout,
            serve_params=args.serve_params,
            bench_params=args.bench_params,
            experiment_dir=experiment_dir,
            num_runs=args.num_runs,
            warmup_num_prompts=args.warmup_num_prompts,
            dry_run=args.dry_run,
            continue_on_error=args.continue_on_error,
        )


def main(args: argparse.Namespace):
    run_main(SweepServeArgs.from_cli_args(args))


if __name__ == "__main__":
    parser = FlexibleArgumentParser(description=SweepServeArgs.parser_help)
    SweepServeArgs.add_cli_args(parser)

    main(parser.parse_args())
