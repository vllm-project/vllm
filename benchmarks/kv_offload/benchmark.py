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
        --baseline origin/main bench
    The baseline ref must have an official wheel at
    https://wheels.vllm.ai/<commit>.

Run selected scenarios:
    python benchmarks/kv_offload/benchmark.py --model MODEL
        --mode tiering --gpu-gib 8 --cpu-gib 16 bench --scenario fit-c16

Run the old tiering suite:
    python benchmarks/kv_offload/benchmark.py --model openai/gpt-oss-120b
        --tensor-parallel-size 2 --mode fs --fs-dir /mnt/nvme bench --full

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
    KVCacheCalibration,
    VLLMServer,
    compare,
    installed_commit,
)

FS_SCRATCH = "bench-scratch"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASELINE = "origin/main"
DEFAULT_SCENARIO = "reload-decode"
PORT = 8000
BLOCK_SIZE = 64
PER_GROUP_BLOCK_BYTES = os.environ.get("PER_GROUP_BLOCK_BYTES")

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


@dataclass
class Capacity:
    """Tier capacity given as requests or bytes; materialize fills both."""

    requests: int | None = None
    bytes: int | None = None

    def __post_init__(self) -> None:
        assert self.requests is None or self.bytes is None, (
            "at most one of requests or bytes may be set"
        )

    def get_num_requests(self) -> int:
        assert self.requests is not None, "not materialized"
        return self.requests

    def get_num_bytes(self) -> int:
        assert self.bytes is not None, "not materialized"
        return self.bytes

    def materialize(self, max_per_request_bytes: float) -> None:
        if self.bytes is None:
            assert self.requests is not None
            self.bytes = int(self.requests * max_per_request_bytes)
        if self.requests is None:
            assert self.bytes is not None
            self.requests = int(self.bytes // max_per_request_bytes)

    def is_materialized(self) -> bool:
        return all([x is not None for x in [self.bytes, self.requests]])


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
    """One benchmark configuration; add entries to SCENARIOS to extend."""

    name: str
    desc: str
    gpu: Capacity
    cpu: Capacity
    prefix_tokens: int
    isl_tokens: int = BENCH_PROMPT_TOKENS
    output_tokens: int = PHASES["prefill"]
    turns: int = BENCH_TURNS
    offload_block_size: int = BLOCK_SIZE
    profile: str = "concurrent"
    concurrency: int | None = None
    request_rate: float | None = None
    prefix_count: int | None = None
    gpu_bytes_are_per_rank: bool = False
    _per_group_block_bytes: float | None = None

    def needs_calibration(self) -> bool:
        return self.gpu.bytes is None or self.cpu.bytes is None

    def max_request_tokens(self) -> int:
        """Tokens one request occupies, including generated output.

        Extra tokens cover tokenizer specials such as BOS.
        """
        return (
            self.prefix_tokens
            + self.turns * (self.isl_tokens + self.output_tokens)
            + 16
        )

    def max_per_request_bytes(self, per_group_block_bytes: float) -> float:
        """Worst-case KV bytes resident for one request at its last turn.

        For gpt-oss-120b,
        FA group: full token history at BLOCK_SIZE tokens per block.
        SWA group: bounded by the 128-token sliding window (2 blocks).
        """
        fa_tokens = (
            self.prefix_tokens
            + self.turns * self.isl_tokens
            + (self.turns - 1) * self.output_tokens
        )
        fa_blocks = fa_tokens / BLOCK_SIZE
        swa_blocks = 128 / BLOCK_SIZE
        return (fa_blocks + swa_blocks) * per_group_block_bytes

    def materialize(self, per_group_block_bytes: float | None) -> None:
        """Resolve each tier's bytes/requests."""
        if not self.needs_calibration():
            if self.gpu.requests is None:
                self.gpu.requests = 0
            if self.cpu.requests is None:
                self.cpu.requests = 0
            return
        if per_group_block_bytes is None:
            raise RuntimeError(
                f"{self.name} needs --gpu-gib/--cpu-gib or gpt-oss calibration"
            )
        self._per_group_block_bytes = per_group_block_bytes
        max_per_request = self.max_per_request_bytes(per_group_block_bytes)
        self.gpu.materialize(max_per_request)
        self.cpu.materialize(max_per_request)

    def kv_cache_bytes_per_rank(self, tensor_parallel_size: int) -> int:
        total_or_rank = self.gpu.get_num_bytes()
        if self.gpu_bytes_are_per_rank:
            return total_or_rank
        return total_or_rank // tensor_parallel_size

    def describe(self) -> None:
        def tier_str(t: Capacity) -> str:
            if t.bytes is None and t.requests is None:
                return "unset"
            bytes_s = f"{t.bytes / 1024**3:.1f}G" if t.bytes is not None else "?"
            reqs_s = t.requests if t.requests is not None else "?"
            return f"{bytes_s} ({reqs_s} requests)"

        load = (
            f"request_rate={self.request_rate}"
            if self.profile == "constant"
            else f"concurrency={self.concurrency}"
        )
        s = f"==== {self.name} == \n"
        s += f" description: {self.desc}\n"
        s += (
            f"  profile={self.profile} {load} turns={self.turns} "
            f"offload_block_size={self.offload_block_size}\n"
        )
        s += (
            f"  prefix_tokens={self.prefix_tokens} "
            f"prefix_count={self.prefix_count} "
            f"isl_tokens={self.isl_tokens} "
            f"output_tokens={self.output_tokens}\n"
        )
        s += f"  gpu={tier_str(self.gpu)}\n"
        s += f"  cpu={tier_str(self.cpu)}\n"
        print(s)


def _tiering_scenario(
    name: str,
    desc: str,
    concurrency: int,
    prefix_tokens: int,
    gpu_requests: int,
    cpu_requests: int,
    *,
    offload_block_size: int = BLOCK_SIZE,
    isl_tokens: int = BENCH_PROMPT_TOKENS,
    phase: str = "prefill",
) -> Scenario:
    return Scenario(
        name,
        desc,
        gpu=Capacity(requests=gpu_requests),
        cpu=Capacity(requests=cpu_requests),
        prefix_tokens=prefix_tokens,
        isl_tokens=isl_tokens,
        output_tokens=PHASES[phase],
        offload_block_size=offload_block_size,
        concurrency=concurrency,
    )


RELOAD_DECODE = Scenario(
    DEFAULT_SCENARIO,
    "fixed request rate with GPU KV pressure, CPU reloads, and ongoing decode",
    gpu=Capacity(),
    cpu=Capacity(),
    prefix_tokens=RELOAD_PREFIX_TOKENS,
    isl_tokens=RELOAD_ISL_TOKENS,
    output_tokens=RELOAD_OUTPUT_TOKENS,
    turns=1,
    profile="constant",
    request_rate=RELOAD_REQUEST_RATE,
    prefix_count=RELOAD_PREFIX_COUNT,
    gpu_bytes_are_per_rank=True,
)

QUICK = [
    _tiering_scenario(
        "fit-c16",
        "cpu kv cache barely used: fits in gpu",
        16,
        20_000,
        17,
        36,
    ),
    _tiering_scenario(
        "tight-c32",
        "cpu kv cache heavily used, never overflows",
        32,
        20_000,
        17,
        36,
    ),
    _tiering_scenario(
        "overflow-c64",
        "cpu kv cache overflows, triggering promotion allocation errors",
        64,
        20_000,
        17,
        36,
    ),
    _tiering_scenario(
        "overflow-c64-large-files",
        "effect of promoting/storing large (1024-token) vs small blocks",
        64,
        20_000,
        17,
        36,
        offload_block_size=1024,
    ),
    _tiering_scenario(
        "overflow-c64-mixed",
        "cpu kv cache overflows, triggering promotion allocation errors;"
        " prefill + decode",
        64,
        20_000,
        17,
        36,
        phase="mixed",
    ),
    _tiering_scenario(
        "large-ctx-c16",
        "Large context prompts with barely enough space in GPU for a few"
        "requests in GPU; CPU can hold a bit more.",
        16,
        100_000,
        4,
        8,
    ),
    _tiering_scenario(
        "staging-cpu",
        "cpu cache is just a staging area (small cpu, big gpu)",
        64,
        20_000,
        32,
        16,
    ),
]

TIERING_SCENARIOS = QUICK + [
    _tiering_scenario(
        "buffered-cpu",
        "cpu cache has slack beyond stores and promotions",
        64,
        20_000,
        32,
        100,
    ),
    _tiering_scenario(
        "large-ctx-large-cpu",
        "100k context with a large cpu tier. But not large enough to hold all requests",
        64,
        100_000,
        4,
        50,
    ),
    _tiering_scenario(
        "large-ctx-small-cpu",
        "100k context with a small cpu tier; (Triggers CPU overflow)",
        64,
        100_000,
        4,
        10,
    ),
    _tiering_scenario(
        "small-ctx-large-cpu",
        "5k context, 1k subsequent ISL, big cpu tier (No CPU overflow)",
        64,
        5_000,
        24,
        96,
        isl_tokens=1024,
    ),
    _tiering_scenario(
        "small-ctx-small-cpu",
        "5k context, 1k subsequent ISL, small cpu tier; (Triggers CPU overflow)",
        64,
        5_000,
        24,
        32,
        isl_tokens=1024,
    ),
]

SCENARIOS = [RELOAD_DECODE, *TIERING_SCENARIOS]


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
        if spec.profile != "constant" or args.request_rate is None:
            updates["profile"] = "concurrent"
    if getattr(args, "prefix_tokens", None) is not None:
        updates["prefix_tokens"] = args.prefix_tokens
    if getattr(args, "prefix_count", None) is not None:
        updates["prefix_count"] = args.prefix_count
    if getattr(args, "output_tokens", None) is not None:
        updates["output_tokens"] = args.output_tokens
    if getattr(args, "isl_tokens", None) is not None:
        updates["isl_tokens"] = args.isl_tokens
    spec = replace(spec, **updates)
    if getattr(args, "gpu_gib", None) is not None:
        spec.gpu = Capacity(bytes=gib(args.gpu_gib))
        spec.gpu_bytes_are_per_rank = True
    if getattr(args, "cpu_gib", None) is not None:
        spec.cpu = Capacity(bytes=gib(args.cpu_gib))
    return spec


def select_scenarios(args: argparse.Namespace) -> list[Scenario]:
    by_name = {sc.name: sc for sc in SCENARIOS}
    if args.command == "run":
        specs = [
            Scenario(
                "adhoc",
                "ad-hoc scenario",
                gpu=Capacity(
                    args.gpu_requests,
                    gib(args.gpu_gib) if args.gpu_gib is not None else None,
                ),
                cpu=Capacity(
                    args.cpu_requests,
                    gib(args.cpu_gib) if args.cpu_gib is not None else None,
                ),
                prefix_tokens=args.prefix_tokens,
                isl_tokens=args.isl_tokens or BENCH_PROMPT_TOKENS,
                output_tokens=PHASES[args.phase or "prefill"],
                offload_block_size=args.offload_block_size,
                concurrency=args.concurrency,
                request_rate=args.request_rate,
                profile="constant" if args.request_rate is not None else "concurrent",
                gpu_bytes_are_per_rank=args.gpu_gib is not None,
            )
        ]
    elif args.command == "bench" and args.full:
        specs = list(TIERING_SCENARIOS)
    elif getattr(args, "scenario", None):
        specs = [by_name[n] for n in args.scenario]
    else:
        specs = [by_name[DEFAULT_SCENARIO]]
    return [apply_intensity_overrides(spec, args) for spec in specs]


def build_kv_transfer_config(
    mode: str,
    spec: Scenario,
    engine_id: str,
    fs_options: FsOptions | None = None,
) -> dict | None:
    """Build the KV transfer config; returns None in gpu mode."""
    if mode == "gpu":
        return None
    extra: dict[str, object] = {
        "cpu_bytes_to_use": spec.cpu.get_num_bytes(),
        "eviction_policy": "lru",
        "block_size": spec.offload_block_size,
    }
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
            self.spec.kv_cache_bytes_per_rank(self.tensor_parallel_size),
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
                    )
                },
            }
        if self.spec.name == DEFAULT_SCENARIO and not result.get("load_count"):
            print(
                "WARNING: reload-decode recorded no KV loads; "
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
            self.mode, self.spec, self.shm_engine_id, self.fs_options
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
        self.session_dir = session_dir
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.run_config = run_config or {}
        self.results: list[dict] = []

    def run(self) -> list[dict]:
        print(f"Session dir: {self.session_dir}/")
        max_gpu = max(spec.gpu.get_num_bytes() for spec in self.specs)
        max_cpu = max(spec.cpu.get_num_bytes() for spec in self.specs)
        print(
            f"{len(self.specs)} runs : "
            f"~{len(self.specs) * (self.max_seconds + 120) // 60} min total ; "
            f" max gpu memory {max_gpu / 1024**3:.1f} G ; "
            f" max cpu memory {max_cpu / 1024**3:.1f} G ; "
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


def visible_gpu_count() -> int | None:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        if not visible.strip():
            return 0
        return len([item for item in visible.split(",") if item.strip()])
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "-L"], text=True, stderr=subprocess.DEVNULL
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
    BenchmarkSession(
        args.mode,
        specs,
        args.port,
        args.bench_seconds,
        args.model,
        args.tensor_parallel_size,
        python,
        session_dir,
        fs_options,
        run_config={
            "label": label,
            "model": args.model,
            "tensor_parallel_size": args.tensor_parallel_size,
            "mode": args.mode,
            "python": str(python),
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
        "--baseline",
        default=DEFAULT_BASELINE,
        help="baseline git ref for A/B compare (default: %(default)s); "
        "installs that commit's official wheel; pass none to run only "
        "the current tree",
    )


def parse_fs_options(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> FsOptions | None:
    if args.mode != "fs":
        return None
    if args.fs_dir is None:
        parser.error("--mode fs requires --fs-dir")
    args.fs_dir = args.fs_dir / FS_SCRATCH
    return FsOptions(args.fs_dir, args.fs_read_threads, args.fs_write_threads)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--bench-seconds",
        type=int,
        default=BENCH_MAX_SECONDS,
        help="max duration per guidellm run in seconds (default: %(default)s)",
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
        help="run the tiering scenario suite instead of reload-decode",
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

    subparsers.add_parser(
        "calibrate",
        help="print the calibrated per-attention-group block size",
    )

    run = subparsers.add_parser("run", help="run one scenario built from explicit args")
    run.add_argument(
        "--offload-block-size",
        type=int,
        required=True,
        help="KV block_size (tokens) written to the offload tier",
    )
    run.add_argument("--cpu-requests", type=int, help="CPU tier capacity in requests")
    run.add_argument("--gpu-requests", type=int, help="GPU tier capacity in requests")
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


def _require_runtime_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace, specs: list[Scenario]
) -> None:
    if not args.model:
        parser.error("--model is required")
    if args.tensor_parallel_size < 1:
        parser.error("--tensor-parallel-size must be >= 1")
    if args.command == "run" and args.prefix_tokens is None:
        parser.error("run requires --prefix-tokens")
    if args.command == "run" and args.concurrency is None and args.request_rate is None:
        parser.error("run requires --concurrency or --request-rate")
    if any(spec.name == DEFAULT_SCENARIO for spec in specs) and (
        args.gpu_gib is None or args.cpu_gib is None
    ):
        parser.error("reload-decode requires --gpu-gib and --cpu-gib")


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

    if args.command == "calibrate":
        if not args.model:
            parser.error("--model is required")
        per_group_block_bytes = KVCacheCalibration(
            args.model,
            args.tensor_parallel_size,
            BLOCK_SIZE,
            PER_GROUP_BLOCK_BYTES,
        ).from_engine()
        print(f"PER_GROUP_BLOCK_BYTES={per_group_block_bytes}")
        return

    fs_options = parse_fs_options(parser, args)
    if args.command == "bench" and args.full and args.scenario:
        parser.error("use either --full or --scenario")
    specs = select_scenarios(args)
    _require_runtime_args(parser, args, specs)

    per_group_block_bytes = None
    if any(spec.needs_calibration() for spec in specs):
        per_group_block_bytes = KVCacheCalibration(
            args.model,
            args.tensor_parallel_size,
            BLOCK_SIZE,
            PER_GROUP_BLOCK_BYTES,
        ).resolve()
        print(f" ===== Using GPU per-group block bytes: {per_group_block_bytes} =====")
    for spec in specs:
        spec.materialize(per_group_block_bytes)
        spec.describe()

    try:
        preflight(args.port, args.tensor_parallel_size)
    except (RuntimeError, subprocess.CalledProcessError) as e:
        sys.exit(f"Preflight failed: {e}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    baseline = None if args.baseline in {None, "", "none"} else args.baseline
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
