# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark KV offload serving with guidellm.

Starts a vLLM server, drives it with `guidellm`, and records per-run
metrics. The default path uses `CPUOffloadingSpec`. `--mode` selects:

- `gpu`: GPU KV only; no kv-transfer-config is passed to vLLM.
- `cpu`: default single-tier CPU offload (`CPUOffloadingSpec`).
- `tiering`: `TieringOffloadingSpec` with a CPU primary tier only.
- `fs`: `TieringOffloadingSpec` with a filesystem secondary tier
  (requires `--fs-dir`).

Default comparison against origin/main:
    python benchmarks/kv_offload/benchmark.py --model MODEL
        --gpu-gib PER_GPU_KV --cpu-gib CPU_KV --request-rate 1
        --bench-seconds 420 --baseline origin/main bench
    The baseline ref must have an official wheel at
    https://wheels.vllm.ai/<commit>.
    For a local PR branch with no official wheel, pass
    `--baseline-python` pointing at that branch's interpreter.
    `--mode gpu` needs only `--gpu-gib`. Other modes also need `--cpu-gib`.

Run selected scenarios:
    python benchmarks/kv_offload/benchmark.py --model MODEL
        --mode tiering --gpu-gib 8 --cpu-gib 16 bench --scenario fit-c16

Run the concurrent suite:
    python benchmarks/kv_offload/benchmark.py --model MODEL
        --gpu-gib 8 --cpu-gib 16 bench --full

List scenarios:
    python benchmarks/kv_offload/benchmark.py list

Compare two session dirs:
    python benchmarks/kv_offload/benchmark.py compare main_dir pr_dir
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import shutil
import socket
import subprocess
import sys
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

from utils import (
    METRICS,
    WHEEL_INDEX,
    GuideLLM,
    VLLMServer,
    compare,
    installed_commit,
    model_max_len,
    resolve_local_model,
    scenario_prefix_count,
)

FS_SCRATCH = "bench-scratch"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASELINE = "origin/main"
DEFAULT_SCENARIO = "reload-decode"
PORT = 8000
BLOCK_SIZE = 64

BENCH_MAX_SECONDS = 420
BENCH_RANDOM_SEED = 889
BENCH_TURNS = 5
BENCH_PROMPT_TOKENS = 4096
PHASES = {"prefill": 1, "mixed": 256}

RELOAD_REQUEST_RATE = 1.0
RELOAD_PREFIX_TOKENS = 2048
RELOAD_PREFIX_COUNT = 64
RELOAD_ISL_TOKENS = 256
RELOAD_OUTPUT_TOKENS = 256


def gib(n: float) -> int:
    return int(n * 1024**3)


def _cell(v: object) -> str:
    """CSV cell: blank for missing, floats rounded to 2 decimals."""
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


@dataclass(frozen=True)
class FsOptions:
    root_dir: Path
    n_read_threads: int | None
    n_write_threads: int | None

    def tier_config(self) -> dict[str, str | int]:
        config: dict[str, str | int] = {
            "type": "fs",
            "root_dir": str(self.root_dir) + "/",
        }
        if self.n_read_threads is not None:
            config["n_read_threads"] = self.n_read_threads
        if self.n_write_threads is not None:
            config["n_write_threads"] = self.n_write_threads
        return config


@dataclass
class Scenario:
    """One request workload; add entries to SCENARIOS to extend."""

    name: str
    desc: str
    prefix_tokens: int
    isl_tokens: int = BENCH_PROMPT_TOKENS
    output_tokens: int = PHASES["prefill"]
    turns: int = BENCH_TURNS
    profile: str = "concurrent"
    concurrency: int | None = None
    request_rate: float | None = None
    prefix_count: int | None = None

    def max_request_tokens(self) -> int:
        """Tokens one request occupies, including generated output.

        Extra tokens cover tokenizer specials such as BOS.
        """
        return (
            self.prefix_tokens
            + self.turns * (self.isl_tokens + self.output_tokens)
            + 16
        )

    def describe(self) -> None:
        load = (
            f"request_rate={self.request_rate}"
            if self.profile == "constant"
            else f"concurrency={self.concurrency}"
        )
        s = f"==== {self.name} == \n"
        s += f" description: {self.desc}\n"
        s += f"  profile={self.profile} {load} turns={self.turns}\n"
        s += (
            f"  prefix_tokens={self.prefix_tokens} "
            f"prefix_count={self.prefix_count} "
            f"isl_tokens={self.isl_tokens} "
            f"output_tokens={self.output_tokens}\n"
        )
        print(s)


RELOAD_DECODE = Scenario(
    DEFAULT_SCENARIO,
    "fixed request rate with shared prefixes and ongoing decode",
    prefix_tokens=RELOAD_PREFIX_TOKENS,
    isl_tokens=RELOAD_ISL_TOKENS,
    output_tokens=RELOAD_OUTPUT_TOKENS,
    turns=1,
    profile="constant",
    request_rate=RELOAD_REQUEST_RATE,
    prefix_count=RELOAD_PREFIX_COUNT,
)

CONCURRENT_SCENARIOS = [
    Scenario(
        "fit-c16",
        "16 concurrent streams with 20k-token shared prefixes",
        prefix_tokens=20_000,
        concurrency=16,
    ),
    Scenario(
        "tight-c32",
        "32 concurrent streams with 20k-token shared prefixes",
        prefix_tokens=20_000,
        concurrency=32,
    ),
    Scenario(
        "overflow-c64",
        "64 concurrent streams with 20k-token shared prefixes",
        prefix_tokens=20_000,
        concurrency=64,
    ),
    Scenario(
        "overflow-c64-mixed",
        "64 concurrent streams with 20k-token prefixes; prefill + decode",
        prefix_tokens=20_000,
        output_tokens=PHASES["mixed"],
        concurrency=64,
    ),
    Scenario(
        "large-ctx-c16",
        "16 concurrent streams with 100k-token shared prefixes",
        prefix_tokens=100_000,
        concurrency=16,
    ),
    Scenario(
        "large-ctx-c64",
        "64 concurrent streams with 100k-token shared prefixes",
        prefix_tokens=100_000,
        concurrency=64,
    ),
    Scenario(
        "small-ctx-c64",
        "64 concurrent streams with 5k-token prefixes and 1k ISL",
        prefix_tokens=5_000,
        isl_tokens=1024,
        concurrency=64,
    ),
]

SCENARIOS = [RELOAD_DECODE, *CONCURRENT_SCENARIOS]


def clone_scenario(spec: Scenario) -> Scenario:
    return copy.deepcopy(spec)


def apply_intensity_overrides(spec: Scenario, args: argparse.Namespace) -> Scenario:
    """Return a copy of spec with CLI intensity overrides applied."""
    spec = clone_scenario(spec)
    updates: dict[str, object] = {}
    if getattr(args, "request_rate", None) is not None:
        updates["request_rate"] = args.request_rate
        updates["profile"] = "constant"
    if getattr(args, "concurrency", None) is not None:
        updates["concurrency"] = args.concurrency
        if args.request_rate is None:
            updates["profile"] = "concurrent"
    if getattr(args, "prefix_tokens", None) is not None:
        updates["prefix_tokens"] = args.prefix_tokens
    if getattr(args, "prefix_count", None) is not None:
        updates["prefix_count"] = args.prefix_count
    if getattr(args, "output_tokens", None) is not None:
        updates["output_tokens"] = args.output_tokens
    if getattr(args, "isl_tokens", None) is not None:
        updates["isl_tokens"] = args.isl_tokens
    return replace(spec, **updates)


def select_scenarios(args: argparse.Namespace) -> list[Scenario]:
    by_name = {sc.name: sc for sc in SCENARIOS}
    if args.command == "run":
        specs = [
            Scenario(
                "adhoc",
                "ad-hoc scenario",
                prefix_tokens=args.prefix_tokens,
                isl_tokens=args.isl_tokens or BENCH_PROMPT_TOKENS,
                output_tokens=PHASES[args.phase or "prefill"],
                concurrency=args.concurrency,
                request_rate=args.request_rate,
                profile="constant" if args.request_rate is not None else "concurrent",
            )
        ]
    elif args.command == "bench" and args.full:
        specs = list(CONCURRENT_SCENARIOS)
    elif getattr(args, "scenario", None):
        specs = [by_name[n] for n in args.scenario]
    else:
        specs = [by_name[DEFAULT_SCENARIO]]
    specs = [apply_intensity_overrides(spec, args) for spec in specs]
    return [
        replace(
            spec,
            prefix_count=scenario_prefix_count(spec.prefix_count, spec.concurrency),
        )
        for spec in specs
    ]


def build_kv_transfer_config(
    mode: str,
    cpu_bytes: int,
    offload_block_size: int | None,
    engine_id: str,
    fs_options: FsOptions | None = None,
) -> dict | None:
    """Build the KV transfer config; returns None in gpu mode."""
    if mode == "gpu":
        return None
    extra: dict[str, object] = {
        "cpu_bytes_to_use": cpu_bytes,
        "eviction_policy": "lru",
    }
    if offload_block_size is not None:
        extra["block_size"] = offload_block_size
    if mode in {"tiering", "fs"}:
        extra["spec_name"] = "TieringOffloadingSpec"
    if mode == "fs":
        assert fs_options is not None
        extra["secondary_tiers"] = [fs_options.tier_config()]
    return {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "engine_id": engine_id,
        "kv_connector_extra_config": extra,
    }


class BenchmarkRun:
    """One benchmark run: cleanup, config, server, load, teardown."""

    def __init__(
        self,
        spec: Scenario,
        mode: str,
        session_dir: Path,
        port: int,
        max_seconds: int,
        model: str,
        tensor_parallel_size: int,
        python: Path,
        gpu_bytes: int,
        cpu_bytes: int | None,
        offload_block_size: int | None,
        fs_options: FsOptions | None = None,
    ) -> None:
        self.fs_options = fs_options
        self.spec = spec
        self.port = port
        self.max_seconds = max_seconds
        self.mode = mode
        self.model = model
        self.tensor_parallel_size = tensor_parallel_size
        self.python = python
        self.gpu_bytes = gpu_bytes
        self.cpu_bytes = cpu_bytes
        self.offload_block_size = offload_block_size
        self.shm_engine_id = f"benchmark_{os.getpid()}"
        self.run_dir = session_dir / spec.name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.guidellm = GuideLLM(port, max_seconds, BENCH_RANDOM_SEED)

    def execute(self) -> dict:
        print("=" * 70)
        print(f"Run: {self.spec.name}")
        print(f"Logs: {self.run_dir}/")
        print("=" * 70)

        print("  [1/5] Cleanup...")
        self._cleanup()
        print("  [2/5] Writing KV transfer config...")
        config_path = self._write_config(self.run_dir / "kv_transfer_config.json")
        print("  [3/5] Starting vLLM server...")
        with VLLMServer(
            self.model,
            BLOCK_SIZE,
            self.tensor_parallel_size,
            self.gpu_bytes,
            self.spec.max_request_tokens(),
            config_path,
            self.port,
            self.run_dir / "vllm.log",
            shm_engine_id=self.shm_engine_id if config_path is not None else None,
            python=self.python,
        ) as server:
            print("  [4/5] Running guidellm benchmark...")
            status, guidellm_result, vllm_metrics = self.guidellm.run(
                self.spec, self.run_dir / "guidellm.log"
            )
            server.assert_running()
            result = {
                "name": self.spec.name,
                "spec": asdict(self.spec),
                "status": status,
                "vllm_metrics": vllm_metrics,
                **guidellm_result,
                **{
                    key: vllm_metrics.get(key)
                    for key in (
                        "avg_load_time_s",
                        "load_bytes",
                        "load_count",
                        "load_time_s",
                        "token_itl_mean",
                        "token_itl_p50",
                        "token_itl_p95",
                        "token_itl_p99",
                        "token_itl_max_ms",
                        "token_itl_gt_50ms",
                        "token_itl_count",
                    )
                },
            }
        if self.mode != "gpu" and not result.get("load_count"):
            print(
                "WARNING: recorded no KV loads; "
                "lower --gpu-gib so prefixes leave the GPU cache, "
                "and keep --cpu-gib large enough to retain those prefixes"
            )
        return result

    def _cleanup(self) -> None:
        if self.mode == "fs":
            assert self.fs_options is not None
            assert self.fs_options.root_dir.name == FS_SCRATCH
            root_dir = self.fs_options.root_dir
            root_dir.mkdir(parents=True, exist_ok=True)
            for entry in root_dir.iterdir():
                if entry.is_dir():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()

    def _write_config(self, path: Path) -> Path | None:
        config = build_kv_transfer_config(
            self.mode,
            0 if self.cpu_bytes is None else self.cpu_bytes,
            self.offload_block_size,
            self.shm_engine_id,
            self.fs_options,
        )
        if config is None:
            print("  GPU mode: skipping KV transfer config.")
            return None
        path.write_text(json.dumps(config, indent=2))
        return path


class BenchmarkSession:
    """Runs a list of specs and checkpoints results into a session dir."""

    def __init__(
        self,
        mode: str,
        specs: list[Scenario],
        port: int,
        max_seconds: int,
        model: str,
        tensor_parallel_size: int,
        python: Path,
        gpu_bytes: int,
        cpu_bytes: int | None,
        offload_block_size: int | None,
        session_dir: Path,
        fs_options: FsOptions | None = None,
        run_config: dict | None = None,
    ) -> None:
        self.fs_options = fs_options
        self.specs = specs
        self.port = port
        self.max_seconds = max_seconds
        self.mode = mode
        self.model = model
        self.tensor_parallel_size = tensor_parallel_size
        self.python = python
        self.gpu_bytes = gpu_bytes
        self.cpu_bytes = cpu_bytes
        self.offload_block_size = offload_block_size
        self.session_dir = session_dir
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.run_config = run_config or {}
        self.results: list[dict] = []

    def run(self) -> list[dict]:
        print(f"Session dir: {self.session_dir}/")
        cpu_gib = (
            "n/a" if self.cpu_bytes is None else f"{self.cpu_bytes / 1024**3:.1f} G"
        )
        print(
            f"{len(self.specs)} runs : "
            f"~{len(self.specs) * (self.max_seconds + 120) // 60} min total ; "
            f" gpu memory {self.gpu_bytes / 1024**3:.1f} G ; "
            f" cpu memory {cpu_gib} ; "
        )

        for i, spec in enumerate(self.specs, 1):
            spec.describe()
            print(f"\n[{i}/{len(self.specs)}]")
            try:
                result = BenchmarkRun(
                    spec,
                    self.mode,
                    self.session_dir,
                    self.port,
                    self.max_seconds,
                    self.model,
                    self.tensor_parallel_size,
                    self.python,
                    self.gpu_bytes,
                    self.cpu_bytes,
                    self.offload_block_size,
                    self.fs_options,
                ).execute()
            except Exception as exc:
                self.results.append(
                    {
                        "name": spec.name,
                        "spec": asdict(spec),
                        "status": "failed",
                        "error": str(exc),
                    }
                )
                self._checkpoint()
                raise
            self.results.append(result)
            self._checkpoint()
            print(f"{spec.name}: {result['status']}")
            for m in METRICS:
                print(f"  {m}: {result.get(m, 'n/a')}")
        print(f"\nAll runs complete. Results in {self.session_dir}/")
        return self.results

    def _write_table(self) -> None:
        """Atomically save scenarios x metrics as CSV."""
        csv_path = self.session_dir / "results.csv"
        tmp_path = csv_path.with_name(csv_path.name + ".tmp")
        with tmp_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["scenario"] + METRICS)
            for r in self.results:
                writer.writerow([r["name"]] + [_cell(r.get(m)) for m in METRICS])
        tmp_path.replace(csv_path)

    def _checkpoint(self) -> None:
        (self.session_dir / "results.json").write_text(
            json.dumps(
                {
                    "mode": self.mode,
                    "config": self.run_config,
                    "results": self.results,
                },
                indent=2,
            )
        )
        self._write_table()


_WSL_NVIDIA_SMI = Path("/usr/lib/wsl/lib/nvidia-smi")


def nvidia_smi_bin() -> str | None:
    """Return an nvidia-smi executable, including the WSL helper path."""
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if _WSL_NVIDIA_SMI.is_file():
        return str(_WSL_NVIDIA_SMI)
    return None


def visible_gpu_count() -> int | None:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        if not visible.strip():
            return 0
        return len([item for item in visible.split(",") if item.strip()])
    smi = nvidia_smi_bin()
    if smi is None:
        return None
    try:
        output = subprocess.check_output(
            [smi, "-L"], text=True, stderr=subprocess.DEVNULL
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return sum(1 for line in output.splitlines() if line.startswith("GPU "))


def preflight(port: int, tensor_parallel_size: int) -> None:
    if shutil.which("guidellm") is None:
        raise RuntimeError("guidellm not found on PATH (pip install guidellm)")
    gpu_count = visible_gpu_count()
    if gpu_count is not None and tensor_parallel_size > gpu_count:
        raise RuntimeError(
            f"--tensor-parallel-size {tensor_parallel_size} exceeds "
            f"{gpu_count} visible GPU(s)"
        )
    probe = socket.socket()
    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        probe.bind(("127.0.0.1", port))
    except OSError:
        raise RuntimeError(
            f"Port {port} is already in use; stop the other server or pass --port."
        ) from None
    finally:
        probe.close()


def git_output(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def git_common_dir(repo: Path) -> Path:
    """Return the shared git dir, including when `repo` is a worktree."""
    common = Path(git_output(repo, "rev-parse", "--git-common-dir"))
    if not common.is_absolute():
        common = repo / common
    return common.resolve()


def prepare_baseline_python(repo: Path, ref: str) -> tuple[Path, str]:
    """Install the official wheel for `ref` into a cached virtualenv."""
    sha = git_output(repo, "rev-parse", ref)
    venv = git_common_dir(repo) / "kv-offload-bench-venvs" / sha
    python = venv / "bin" / "python"
    installed = installed_commit(python) if python.exists() else None
    if installed and sha.startswith(installed):
        return python, sha
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv is required to install the baseline wheel")
    if not python.exists():
        subprocess.check_call([uv, "venv", "--python", sys.executable, str(venv)])
    print(f"Installing official vLLM wheel for {sha}...")
    try:
        subprocess.check_call(
            [
                uv,
                "pip",
                "install",
                "--python",
                str(python),
                "vllm",
                "--torch-backend=auto",
                "--extra-index-url",
                WHEEL_INDEX.format(sha=sha),
            ]
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"no official vLLM wheel for {ref} ({sha}); "
            f"see {WHEEL_INDEX.format(sha=sha)}"
        ) from exc
    installed = installed_commit(python)
    if not installed or not sha.startswith(installed):
        raise RuntimeError(f"baseline vLLM commit {installed!r} does not match {sha}")
    return python, sha


def run_session(
    args: argparse.Namespace,
    specs: list[Scenario],
    fs_options: FsOptions | None,
    python: Path,
    session_dir: Path,
    label: str,
) -> Path:
    print(f"===== {label}: {python} =====")
    gpu_bytes = gib(args.gpu_gib)
    cpu_bytes = None if args.mode == "gpu" else gib(args.cpu_gib)
    BenchmarkSession(
        args.mode,
        specs,
        args.port,
        args.bench_seconds,
        args.model,
        args.tensor_parallel_size,
        python,
        gpu_bytes,
        cpu_bytes,
        args.offload_block_size,
        session_dir,
        fs_options,
        run_config={
            "label": label,
            "model": args.model,
            "tensor_parallel_size": args.tensor_parallel_size,
            "mode": args.mode,
            "python": str(python),
            "gpu_gib": args.gpu_gib,
            "cpu_gib": args.cpu_gib,
            "offload_block_size": args.offload_block_size,
            "bench_seconds": args.bench_seconds,
            "scenarios": [spec.name for spec in specs],
        },
    ).run()
    return session_dir


def main() -> None:
    try:
        _main()
    except (RuntimeError, subprocess.CalledProcessError) as e:
        sys.exit(f"ERROR: {e}")


def add_fs_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("Filesystem tier options")
    group.add_argument("--fs-dir", type=Path, help="folder backing the FS tier")
    group.add_argument(
        "--fs-read-threads",
        type=int,
        default=16,
        help="number of read-priority I/O threads",
    )
    group.add_argument(
        "--fs-write-threads",
        type=int,
        default=16,
        help="number of write-priority I/O threads",
    )


def add_runtime_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        help="model name or local path passed to vllm serve",
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="number of GPUs (default: %(default)s)",
    )
    parser.add_argument(
        "--gpu-gib",
        type=float,
        help="per-GPU KV cache size in GiB",
    )
    parser.add_argument(
        "--cpu-gib",
        type=float,
        help="CPU tier budget in GiB",
    )
    parser.add_argument(
        "--request-rate",
        type=float,
        help="constant request rate in requests/second",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        help="concurrent streams for concurrent scenarios",
    )
    parser.add_argument("--prefix-tokens", type=int, help="shared prefix length")
    parser.add_argument("--prefix-count", type=int, help="number of shared prefixes")
    parser.add_argument("--output-tokens", type=int, help="generated tokens per turn")
    parser.add_argument("--isl-tokens", type=int, help="per-turn prompt tokens")
    parser.add_argument(
        "--offload-block-size",
        type=int,
        help="KV block_size (tokens) written to the offload tier; "
        "omit to use the engine GPU block size",
    )
    parser.add_argument(
        "--baseline",
        default=DEFAULT_BASELINE,
        help="baseline git ref for A/B compare (default: %(default)s); "
        "installs that commit's official wheel; pass none to run only "
        "the current tree",
    )
    parser.add_argument(
        "--baseline-python",
        type=Path,
        help="interpreter for the baseline arm; skips the official wheel "
        "install so a local PR branch can be compared",
    )


def parse_fs_options(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> FsOptions | None:
    if args.mode != "fs":
        return None
    if args.fs_dir is None:
        parser.error("--mode fs requires --fs-dir")
    args.fs_dir = (args.fs_dir / FS_SCRATCH).resolve()
    return FsOptions(args.fs_dir, args.fs_read_threads, args.fs_write_threads)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--bench-seconds",
        type=int,
        default=BENCH_MAX_SECONDS,
        help="GuideLLM measurement window per scenario in seconds "
        "(default: %(default)s); A/B runs must use the same value",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=PORT,
        help="port for the vLLM server (default: %(default)s)",
    )
    parser.add_argument(
        "--mode",
        choices=["gpu", "cpu", "tiering", "fs"],
        default="cpu",
        help="offload configuration (default: %(default)s)",
    )
    add_runtime_args(parser)
    add_fs_args(parser)
    subparsers = parser.add_subparsers(dest="command", required=True)

    bench = subparsers.add_parser(
        "bench", help="run reload-decode, selected scenarios, or the full suite"
    )
    bench.add_argument(
        "--scenario",
        nargs="+",
        metavar="NAME",
        help="scenarios to run (see `list`)",
        choices=[sc.name for sc in SCENARIOS],
    )
    bench.add_argument(
        "--full",
        action="store_true",
        help="run the concurrent scenario suite instead of reload-decode",
    )

    bench_scenario = subparsers.add_parser(
        "bench-scenario", help="run named scenarios against a vLLM server"
    )
    bench_scenario.add_argument(
        "--scenario",
        nargs="+",
        required=True,
        metavar="NAME",
        help="scenarios to run (see `list`)",
        choices=[sc.name for sc in SCENARIOS],
    )

    run = subparsers.add_parser("run", help="run one scenario built from explicit args")
    run.add_argument(
        "--phase", choices=sorted(PHASES), help="prefill or mixed (default: prefill)"
    )

    subparsers.add_parser("list", help="list scenarios")

    compare_parser = subparsers.add_parser("compare", help="compare two session dirs")
    compare_parser.add_argument("session_a", type=Path, metavar="MAIN_DIR")
    compare_parser.add_argument("session_b", type=Path, metavar="PR_DIR")
    compare_parser.add_argument(
        "--with-vllm-metrics",
        action="store_true",
        help="Include all vLLM counter deltas in the comparison",
    )
    return parser


def require_scenario_model_len(model: str, specs: list[Scenario]) -> None:
    limit = model_max_len(model)
    if limit is None:
        return
    for spec in specs:
        needed = spec.max_request_tokens()
        if needed > limit:
            raise RuntimeError(
                f"{spec.name} needs max_model_len={needed}, "
                f"but {model} supports {limit}"
            )


def _require_runtime_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    if not args.model:
        parser.error("--model is required")
    if args.tensor_parallel_size < 1:
        parser.error("--tensor-parallel-size must be >= 1")
    if args.command == "run" and args.prefix_tokens is None:
        parser.error("run requires --prefix-tokens")
    if args.command == "run" and args.concurrency is None and args.request_rate is None:
        parser.error("run requires --concurrency or --request-rate")
    if args.gpu_gib is None:
        parser.error("--gpu-gib is required")
    if args.mode != "gpu" and args.cpu_gib is None:
        parser.error(f"--mode {args.mode} requires --cpu-gib")


def _main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "list":
        for sc in SCENARIOS:
            sc.describe()
        return

    if args.command == "compare":
        compare(
            args.session_a,
            args.session_b,
            with_vllm_metrics=args.with_vllm_metrics,
        )
        return

    fs_options = parse_fs_options(parser, args)
    if args.command == "bench" and args.full and args.scenario:
        parser.error("use either --full or --scenario")
    specs = select_scenarios(args)
    _require_runtime_args(parser, args)
    args.model = resolve_local_model(args.model)
    require_scenario_model_len(args.model, specs)
    for spec in specs:
        spec.describe()

    try:
        preflight(args.port, args.tensor_parallel_size)
    except (RuntimeError, subprocess.CalledProcessError) as e:
        sys.exit(f"Preflight failed: {e}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    baseline = None if args.baseline in {None, "", "none"} else args.baseline
    if args.baseline_python is not None and baseline is None:
        parser.error("--baseline-python requires --baseline")
    if baseline is None:
        run_session(
            args,
            specs,
            fs_options,
            Path(sys.executable),
            Path(f"benchmark_session_{stamp}"),
            "head",
        )
        return

    if args.baseline_python is not None:
        baseline_python = args.baseline_python
        if not baseline_python.is_file():
            raise RuntimeError(f"--baseline-python {baseline_python} is not a file")
        sha = git_output(REPO_ROOT, "rev-parse", baseline)
    else:
        baseline_python, sha = prepare_baseline_python(REPO_ROOT, baseline)
    root = Path(f"benchmark_compare_{stamp}")
    baseline_dir = run_session(
        args,
        [clone_scenario(spec) for spec in specs],
        fs_options,
        baseline_python,
        root / f"baseline_{sha[:12]}",
        f"baseline {baseline}",
    )
    head_dir = run_session(
        args,
        specs,
        fs_options,
        Path(sys.executable),
        root / "head",
        "head",
    )
    compare(baseline_dir, head_dir)


if __name__ == "__main__":
    main()
