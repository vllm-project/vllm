# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Utilities for running KV offload serving benchmark scenarios."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from prometheus_client.parser import text_string_to_metric_families

if TYPE_CHECKING:
    from benchmark import Scenario


VLLM_GRACEFUL_SHUTDOWN_TIMEOUT_S = 45.0
VLLM_FORCE_SHUTDOWN_TIMEOUT_S = 45.0
VLLM_PORT_RELEASE_TIMEOUT_S = 15.0
GUIDELLM_TIMEOUT_BUFFER_S = 240
WHEEL_INDEX = "https://wheels.vllm.ai/{sha}"
DEFAULT_PREFIX_COUNT = 256
_MAX_LEN_KEYS = (
    "max_position_embeddings",
    "model_max_length",
    "max_seq_len",
    "n_positions",
    "seq_length",
)


def venv_root(python: Path) -> Path:
    return python.parent.parent


def resolve_local_model(model: str) -> str:
    path = Path(model)
    return str(path.resolve()) if path.exists() else model


def scenario_prefix_count(prefix_count: int | None, concurrency: int | None) -> int:
    if prefix_count is not None:
        return prefix_count
    if concurrency is not None:
        return max(4 * concurrency, DEFAULT_PREFIX_COUNT)
    return DEFAULT_PREFIX_COUNT


def _config_max_len(config: dict) -> int | None:
    for key in _MAX_LEN_KEYS:
        value = config.get(key)
        if isinstance(value, int) and value > 0:
            return value
    text = config.get("text_config")
    if isinstance(text, dict):
        return _config_max_len(text)
    return None


def _read_json(path: Path) -> dict | None:
    try:
        config = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return config if isinstance(config, dict) else None


def _hf_hub_cache() -> Path:
    if cache := os.environ.get("HF_HUB_CACHE") or os.environ.get(
        "HUGGINGFACE_HUB_CACHE"
    ):
        return Path(cache)
    home = os.environ.get("HF_HOME")
    root = Path(home) if home else Path.home() / ".cache" / "huggingface"
    return root / "hub"


def _cached_hub_config(model: str) -> dict | None:
    repo = _hf_hub_cache() / ("models--" + model.replace("/", "--"))
    snapshots = repo / "snapshots"
    candidates: list[Path] = []
    ref = repo / "refs" / "main"
    if ref.is_file():
        with contextlib.suppress(OSError):
            candidates.append(snapshots / ref.read_text().strip() / "config.json")
    if snapshots.is_dir():
        candidates.extend(sorted(snapshots.glob("*/config.json")))
    for path in candidates:
        config = _read_json(path)
        if config is not None:
            return config
    return None


def _hub_model_config(model: str) -> dict | None:
    if "/" not in model:
        return None
    config = _cached_hub_config(model)
    if config is not None:
        return config
    try:
        url = f"https://huggingface.co/{model}/resolve/main/config.json"
        with urlopen(url, timeout=30) as response:
            config = json.loads(response.read().decode())
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None
    return config if isinstance(config, dict) else None


def model_max_len(model: str) -> int | None:
    local = Path(model)
    if local.is_dir() and (local / "config.json").is_file():
        config = _read_json(local / "config.json")
    else:
        config = _hub_model_config(model)
    return _config_max_len(config) if config is not None else None


def installed_commit(python: Path) -> str | None:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    try:
        version = subprocess.check_output(
            [str(python), "-c", "import vllm; print(vllm.__version__)"],
            cwd=venv_root(python),
            env=env,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    if "+g" not in version:
        return None
    return version.rsplit("+g", 1)[1]


METRICS = [
    "request_throughput",
    "output_token_throughput",
    "itl_p95",
    "token_itl_p95",
    "token_itl_p99",
    "token_itl_max_ms",
    "token_itl_gt_50ms",
    "avg_load_time_s",
    "load_bytes",
    "request_latency_mean",
    "request_latency_p99",
    "total_token_throughput",
    "ttft_mean",
    "ttft_p50",
    "ttft_p95",
    "ttft_p99",
    "itl_mean",
    "itl_p50",
    "itl_p99",
    "token_itl_mean",
    "token_itl_p50",
    "token_itl_count",
    "load_count",
    "load_time_s",
]
VLLM_METRICS = {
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
}

LOAD_TIME_COUNTER = "vllm:kv_offload_load_time_total"
LOAD_BYTES_COUNTER = "vllm:kv_offload_load_bytes_total"
LOAD_SIZE_COUNT = "vllm:kv_offload_load_size_count"
TOKEN_ITL_HISTOGRAM = "vllm:inter_token_latency_seconds"
TOKEN_ITL_STALL_S = 0.05


class _SignalHandlers:
    def __init__(self, handler) -> None:
        self.handler = handler
        self.previous_handlers: dict[int, object] = {}

    def install(self) -> None:
        assert not self.previous_handlers, "signal handlers are already installed"
        self.previous_handlers = {
            signal.SIGINT: signal.getsignal(signal.SIGINT),
            signal.SIGTERM: signal.getsignal(signal.SIGTERM),
        }
        signal.signal(signal.SIGINT, self.handler)
        signal.signal(signal.SIGTERM, self.handler)

    def restore(self) -> None:
        for signum, previous_handler in self.previous_handlers.items():
            signal.signal(signum, previous_handler)
        self.previous_handlers = {}

    def __enter__(self) -> _SignalHandlers:
        self.install()
        return self

    def __exit__(self, *exc) -> None:
        self.restore()


class VLLMServer:
    """Lifecycle of a single `vllm serve` process."""

    def __init__(
        self,
        model: str,
        block_size: int,
        tensor_parallel_size: int,
        kv_cache_bytes: int,
        max_model_len: int,
        config_path: Path | None,
        port: int,
        log_path: Path,
        shm_engine_id: str | None = None,
        python: Path | None = None,
    ) -> None:
        self.model = model
        self.block_size = block_size
        self.tensor_parallel_size = tensor_parallel_size
        self.kv_cache_bytes = kv_cache_bytes
        self.max_model_len = max_model_len
        self.config_path = config_path
        self.port = port
        self.log_path = log_path
        self.shm_engine_id = shm_engine_id
        self.python = Path(sys.executable) if python is None else python
        self.proc: subprocess.Popen | None = None
        self.signal_handlers = _SignalHandlers(self._handle_termination)
        self.graceful_shutdown_timeout_s = VLLM_GRACEFUL_SHUTDOWN_TIMEOUT_S
        self.force_shutdown_timeout_s = VLLM_FORCE_SHUTDOWN_TIMEOUT_S
        self.port_release_timeout_s = VLLM_PORT_RELEASE_TIMEOUT_S
        self._stopped = False
        self.pgid: int | None = None

    def _handle_termination(self, signum: int, _frame: object) -> None:
        if self._stopped:
            return
        self.stop()
        raise SystemExit(128 + signum)

    def start(self) -> None:
        env = dict(os.environ, PYTHONHASHSEED="0")
        env.setdefault("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", "30")
        env.pop("PYTHONPATH", None)
        cmd = [
            str(self.python),
            "-m",
            "vllm.entrypoints.cli.main",
            "serve",
            self.model,
            "--tensor-parallel-size",
            str(self.tensor_parallel_size),
            "--kv-cache-memory-bytes",
            str(self.kv_cache_bytes),
            "--max-model-len",
            str(self.max_model_len),
            "--block-size",
            str(self.block_size),
        ]
        if self.config_path is not None:
            cmd += ["--kv-transfer-config", self.config_path.read_text()]
        cmd += [
            "--enforce-eager",
            "--enable-prefix-caching",
            "--no-disable-hybrid-kv-cache-manager",
            "--port",
            str(self.port),
        ]
        self.signal_handlers.install()
        try:
            with self.log_path.open("w") as log:
                self.proc = subprocess.Popen(
                    cmd,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    cwd=venv_root(self.python),
                    start_new_session=True,
                )
            self.pgid = self.proc.pid
        except BaseException:
            self.signal_handlers.restore()
            raise

    def wait_ready(self, timeout: int = 1800) -> None:
        assert self.proc is not None
        print(f"      Waiting for vLLM on port {self.port}...")
        deadline = time.monotonic() + timeout
        url = f"http://127.0.0.1:{self.port}/v1/models"
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(self._crash_report("crashed during startup"))
            try:
                urlopen(url, timeout=5)
                print("      vLLM is ready!")
                return
            except HTTPError as exc:
                if 400 <= exc.code < 500:
                    raise RuntimeError(
                        self._crash_report(f"readiness probe returned HTTP {exc.code}")
                    ) from exc
            except OSError:
                pass
            time.sleep(5)
        raise RuntimeError(
            self._crash_report("timed out waiting to accept connections")
        )

    def stop(self) -> None:
        """Stop the server and wait for its process group to exit."""
        if self._stopped:
            return
        self._stopped = True
        proc = self.proc
        if proc is None:
            return

        try:
            pgid = self.pgid
            deadline = time.monotonic() + self.graceful_shutdown_timeout_s
            if proc.poll() is None:
                print(f"      Sending SIGTERM to vLLM process {proc.pid}...")
                proc.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=max(0, deadline - time.monotonic()))

            # Wait for the process group to exit
            while self._find_process_group_members(pgid):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(5, remaining))

            if proc.poll() is None or self._find_process_group_members(pgid):
                print(
                    "      The vLLM process group did not exit gracefully. "
                    "Force killing its process group..."
                )
                self._signal_process_group(pgid, signal.SIGKILL)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=self.force_shutdown_timeout_s)

            if proc.poll() is None:
                raise RuntimeError(
                    f"vLLM process ({proc.pid}) could NOT be killed; GPU VRAM is "
                    "likely still locked. Aborting to prevent cascading failures."
                )

            if survivors := self._find_process_group_members(pgid):
                print(
                    f"      WARNING: vLLM workers {survivors} are still alive "
                    "after shutdown. Continuing."
                )

            if not self._wait_for_port_release():
                raise RuntimeError(
                    f"Port {self.port} did not become available within "
                    f"{self.port_release_timeout_s}s after vLLM shutdown."
                )
            print("      vLLM successfully terminated.")
        finally:
            try:
                self._cleanup_shm()
            finally:
                self.signal_handlers.restore()

    def _signal_process_group(self, pgid: int | None, signum: int) -> None:
        if pgid is None:
            return
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, signum)

    @staticmethod
    def _find_process_group_members(pgid: int | None) -> list[int]:
        if pgid is None:
            return []
        members: list[int] = []
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            with contextlib.suppress(OSError):
                if os.getpgid(pid) == pgid and VLLMServer._process_exists(pid):
                    members.append(pid)
        return members

    @staticmethod
    def _process_exists(pid: int) -> bool:
        state = VLLMServer._process_state(pid)
        if state is None or state == "Z":
            return False
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return True

    @staticmethod
    def _process_state(pid: int) -> str | None:
        try:
            status = Path(f"/proc/{pid}/status").read_text()
        except OSError:
            return None
        for line in status.splitlines():
            if line.startswith("State:"):
                return line.split()[1]
        raise RuntimeError(f"/proc/{pid}/status has no State line")

    def _port_available(self) -> bool:
        try:
            with socket.socket() as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", self.port))
            return True
        except OSError:
            return False

    def _wait_for_port_release(self) -> bool:
        deadline = time.monotonic() + self.port_release_timeout_s
        while time.monotonic() < deadline:
            if self._port_available():
                return True
            time.sleep(0.5)
        return self._port_available()

    def _cleanup_shm(self) -> None:
        if self.shm_engine_id is None:
            return

        uid = os.getuid()
        pattern = f"vllm_offload_{self.shm_engine_id}.mmap*"
        for shm in Path("/dev/shm").glob(pattern):
            if shm.stat().st_uid == uid:
                shm.unlink()

    def assert_running(self) -> None:
        """Raise if the server exited before expected."""
        assert self.proc is not None
        return_code = self.proc.poll()
        if return_code is not None:
            raise RuntimeError(
                self._crash_report(f"Exited before expected: return code {return_code}")
            )

    def _crash_report(self, why: str) -> str:
        assert self.proc is not None
        tail = "\n".join(self.log_path.read_text().splitlines()[-20:])
        return (
            f"vLLM process (PID {self.proc.pid}) {why}.\n"
            f"Last 20 lines of {self.log_path}:\n{tail}"
        )

    def __enter__(self) -> VLLMServer:
        self._cleanup_shm()
        self.start()
        try:
            self.wait_ready()
        except BaseException:
            self.stop()
            raise
        # cleanup safe as we only unlink the mmaps.
        # kernel will free the memory when the process exits.
        self._cleanup_shm()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


class BenchDriver:
    def __init__(self, port: int) -> None:
        self.port = port

    def _scrape_counters(self) -> dict:
        with urlopen(f"http://127.0.0.1:{self.port}/metrics", timeout=5) as response:
            body = response.read().decode()
        return parse_metric_samples(body)

    @contextlib.contextmanager
    def capture_metrics(self):
        """Collect labeled counter deltas over a benchmark run."""
        metrics = {}
        before = None
        try:
            before = self._scrape_counters()
        except (OSError, ValueError) as exc:
            metrics["error"] = f"Before run: {exc}"
        try:
            yield metrics
        finally:
            try:
                after = self._scrape_counters()
            except (OSError, ValueError) as exc:
                metrics.setdefault("error", f"After run: {exc}")
            else:
                if before is not None:
                    metrics["counters"] = [
                        {
                            "name": name,
                            "labels": dict(labels),
                            "delta": value - before.get((name, labels), 0),
                        }
                        for (name, labels), value in sorted(after.items())
                    ]
                    metrics.update(derive_offload_metrics(before, after))


class GuideLLM(BenchDriver):
    """Drives the guidellm load against a running server and parses metrics."""

    def __init__(
        self,
        port: int,
        max_seconds: int,
        random_seed: int,
    ) -> None:
        super().__init__(port)
        self.max_seconds = max_seconds
        self.random_seed = random_seed

    def run(self, spec: Scenario, log_path: Path) -> tuple[str, dict, dict]:
        prefix_count = scenario_prefix_count(spec.prefix_count, spec.concurrency)
        data = {
            "kind": "synthetic_text",
            "prompt_tokens": spec.isl_tokens,
            "output_tokens": spec.output_tokens,
            "turns": spec.turns,
            "prefix_buckets": [
                {
                    "bucket_weight": 100,
                    "prefix_count": prefix_count,
                    "prefix_tokens": spec.prefix_tokens,
                }
            ],
        }
        if spec.profile == "constant":
            assert spec.request_rate is not None
            profile = f"kind=constant,rate={spec.request_rate}"
        else:
            assert spec.concurrency is not None
            profile = f"kind=concurrent,streams={spec.concurrency}"
        cmd = [
            "guidellm",
            "run",
            "--backend",
            (
                "kind=openai_http,"
                f"target=http://127.0.0.1:{self.port},"
                "request_format=/v1/completions"
            ),
            "--profile",
            profile,
            "--constraint",
            f"kind=max_duration,seconds={self.max_seconds}",
            "--seed",
            f"kind=static,value={self.random_seed}",
            "--data",
            json.dumps(data),
            "--output",
            f"kind=json,path={log_path.parent / 'guidellm.json'}",
        ]
        with self.capture_metrics() as metrics, log_path.open("w") as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            timeout = self.max_seconds + GUIDELLM_TIMEOUT_BUFFER_S
            try:
                return_code = proc.wait(timeout=timeout)
            except BaseException as exc:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                if isinstance(exc, subprocess.TimeoutExpired):
                    raise RuntimeError(
                        f"GuideLLM timed out after {timeout}s. See {log_path}"
                    ) from exc
                raise
        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, cmd)
        result = parse_guidellm_report(log_path.with_name("guidellm.json"))
        status = self.status_from_request_totals(result["request_totals"])
        return status, result, metrics

    @staticmethod
    def status_from_request_totals(request_totals: dict[str, int]) -> str:
        if request_totals["successful"] == 0:
            return "failed"
        if request_totals["errored"] > 0:
            return "partial"
        return "ok"


def parse_metric_samples(body: str) -> dict:
    """Parse Prometheus text into labeled counter and histogram samples."""
    samples = {}
    for family in text_string_to_metric_families(body):
        for sample in family.samples:
            if sample.name.endswith("_total") or sample.name.endswith(
                ("_count", "_sum", "_bucket")
            ):
                samples[(sample.name, tuple(sorted(sample.labels.items())))] = (
                    sample.value
                )
    return samples


def _sum_metric(samples: dict, name: str) -> float:
    return sum(
        value for (sample_name, _), value in samples.items() if sample_name == name
    )


def _histogram_buckets(samples: dict, name: str) -> list[tuple[float, float]]:
    buckets: dict[float, float] = {}
    bucket_name = f"{name}_bucket"
    for (sample_name, labels), value in samples.items():
        if sample_name != bucket_name:
            continue
        le = dict(labels).get("le")
        if le is None:
            continue
        buckets[float(le)] = buckets.get(float(le), 0.0) + value
    return sorted(buckets.items())


def _histogram_delta(before: dict, after: dict, name: str) -> list[tuple[float, float]]:
    before_buckets = dict(_histogram_buckets(before, name))
    delta = []
    for le, count in _histogram_buckets(after, name):
        delta.append((le, count - before_buckets.get(le, 0.0)))
    return delta


def _histogram_percentile(
    buckets: list[tuple[float, float]], quantile: float
) -> float | None:
    if not buckets or buckets[-1][1] <= 0:
        return None
    rank = quantile * buckets[-1][1]
    prev_le = 0.0
    prev_count = 0.0
    for le, count in buckets:
        if count >= rank:
            if le == float("inf"):
                return prev_le
            width = count - prev_count
            if width <= 0:
                return le
            return prev_le + (rank - prev_count) / width * (le - prev_le)
        if le != float("inf"):
            prev_le = le
        prev_count = count
    return prev_le


def _histogram_max_bound(buckets: list[tuple[float, float]]) -> float | None:
    prev_count = 0.0
    max_le = None
    for le, count in buckets:
        if count > prev_count:
            max_le = None if le == float("inf") else le
        prev_count = count
    return max_le


def derive_token_itl_metrics(before: dict, after: dict) -> dict[str, float | None]:
    """Per-token ITL from the vLLM inter-token latency histogram."""
    count = _sum_metric(after, f"{TOKEN_ITL_HISTOGRAM}_count") - _sum_metric(
        before, f"{TOKEN_ITL_HISTOGRAM}_count"
    )
    total = _sum_metric(after, f"{TOKEN_ITL_HISTOGRAM}_sum") - _sum_metric(
        before, f"{TOKEN_ITL_HISTOGRAM}_sum"
    )
    buckets = _histogram_delta(before, after, TOKEN_ITL_HISTOGRAM)
    stall_count = None
    if buckets:
        below = 0.0
        for le, bucket_count in buckets:
            if le <= TOKEN_ITL_STALL_S:
                below = bucket_count
        stall_count = max(count - below, 0.0)
    p50 = _histogram_percentile(buckets, 0.50)
    p95 = _histogram_percentile(buckets, 0.95)
    p99 = _histogram_percentile(buckets, 0.99)
    max_bound = _histogram_max_bound(buckets)
    return {
        "token_itl_count": count or None,
        "token_itl_mean": (1000.0 * total / count) if count else None,
        "token_itl_p50": None if p50 is None else 1000.0 * p50,
        "token_itl_p95": None if p95 is None else 1000.0 * p95,
        "token_itl_p99": None if p99 is None else 1000.0 * p99,
        "token_itl_max_ms": None if max_bound is None else 1000.0 * max_bound,
        "token_itl_gt_50ms": stall_count,
    }


def derive_offload_metrics(before: dict, after: dict) -> dict[str, float | None]:
    """Average load time and bytes from counter/histogram deltas."""
    load_time = _sum_metric(after, LOAD_TIME_COUNTER) - _sum_metric(
        before, LOAD_TIME_COUNTER
    )
    load_bytes = _sum_metric(after, LOAD_BYTES_COUNTER) - _sum_metric(
        before, LOAD_BYTES_COUNTER
    )
    load_count = _sum_metric(after, LOAD_SIZE_COUNT) - _sum_metric(
        before, LOAD_SIZE_COUNT
    )
    avg_load_time = load_time / load_count if load_count else None
    metrics = {
        "load_time_s": load_time,
        "load_bytes": load_bytes,
        "load_count": load_count,
        "avg_load_time_s": avg_load_time,
    }
    metrics.update(derive_token_itl_metrics(before, after))
    return metrics


def parse_guidellm_report(json_path: Path) -> dict:
    """Extract aggregate metrics from the guidellm JSON report.

    guidellm also records per-request stats under `requests`; those are
    dropped after extraction to keep the report file small.
    """
    report = json.loads(json_path.read_text())
    benchmark = report["benchmarks"][0]
    metrics = benchmark["metrics"]
    request_totals = metrics.get("request_totals")
    if not isinstance(request_totals, dict) or any(
        type(request_totals.get(key)) is not int or request_totals[key] < 0
        for key in ("successful", "errored", "incomplete", "total")
    ):
        raise RuntimeError(f"Invalid GuideLLM request totals in {json_path}")

    def successful(field: str) -> dict:
        return metrics.get(field, {}).get("successful") or {}

    def percentile(field: str, p: str) -> float | None:
        return successful(field).get("percentiles", {}).get(p)

    result = {
        "request_totals": request_totals,
        "request_throughput": successful("requests_per_second").get("mean"),
        "request_latency_mean": successful("request_latency").get("mean"),
        "request_latency_p99": percentile("request_latency", "p99"),
        "output_token_throughput": successful("output_tokens_per_second").get("mean"),
        "total_token_throughput": successful("tokens_per_second").get("mean"),
        "ttft_mean": successful("time_to_first_token_ms").get("mean"),
        "ttft_p50": percentile("time_to_first_token_ms", "p50"),
        "ttft_p95": percentile("time_to_first_token_ms", "p95"),
        "ttft_p99": percentile("time_to_first_token_ms", "p99"),
        "itl_mean": successful("inter_token_latency_ms").get("mean"),
        "itl_p50": percentile("inter_token_latency_ms", "p50"),
        "itl_p95": percentile("inter_token_latency_ms", "p95"),
        "itl_p99": percentile("inter_token_latency_ms", "p99"),
    }
    benchmark.pop("requests", None)
    json_path.write_text(json.dumps(report, indent=2))
    return {k: v for k, v in result.items() if v is not None}


def compare(
    session_a: Path,
    session_b: Path,
    *,
    with_vllm_metrics: bool = False,
) -> None:
    def load(d: Path) -> tuple[str, dict, dict]:
        data = json.loads((d / "results.json").read_text())
        return (
            data["mode"],
            {r["name"]: r for r in data["results"]},
            data.get("config") or {},
        )

    def counters(run: dict) -> dict:
        return {
            (counter["name"], tuple(sorted(counter["labels"].items()))): counter[
                "delta"
            ]
            for counter in run.get("vllm_metrics", {}).get("counters", [])
        }

    def format_counter(value: float | None) -> str:
        if value is None:
            return "None"
        for scale, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
            if abs(value) >= scale:
                return f"{value / scale:.2f}{suffix}"
        return f"{value:.2f}"

    mode_a, a, config_a = load(session_a)
    mode_b, b, config_b = load(session_b)
    seconds_a = config_a.get("bench_seconds")
    seconds_b = config_b.get("bench_seconds")
    if seconds_a is not None and seconds_b is not None and seconds_a != seconds_b:
        raise RuntimeError(
            f"bench_seconds mismatch: {session_a} used {seconds_a}, "
            f"{session_b} used {seconds_b}"
        )
    names = sorted(a.keys() & b.keys())
    print(f"A = {session_a.name}")
    print(f"  Mode: {mode_a}")
    if seconds_a is not None:
        print(f"  Bench seconds: {seconds_a}")
    print(f"  Scenarios: {', '.join(sorted(a)) or 'None'}")
    print(f"B = {session_b.name}")
    print(f"  Mode: {mode_b}")
    if seconds_b is not None:
        print(f"  Bench seconds: {seconds_b}")
    print(f"  Scenarios: {', '.join(sorted(b)) or 'None'}")
    for name in names:
        print(f"\n{name}")
        print(f"{'source':<8}  {'A':>14}  {'B':>14}  {'change':>9}  metric")
        for metric in METRICS:
            va, vb = a[name].get(metric), b[name].get(metric)
            baseline = float(va) if va is not None else None
            candidate = float(vb) if vb is not None else None
            change = "n/a"
            if baseline and candidate is not None:
                delta = (candidate - baseline) / baseline * 100
                change = f"{delta:+.2f}%"
            display_a = "None" if baseline is None else f"{baseline:.2f}"
            display_b = "None" if candidate is None else f"{candidate:.2f}"
            source = "vLLM" if metric in VLLM_METRICS else "GuideLLM"
            print(
                f"{source:<8}  {display_a:>14}  {display_b:>14}  {change:>9}  {metric}"
            )
        if not with_vllm_metrics:
            continue
        counters_a, counters_b = counters(a[name]), counters(b[name])
        for key in sorted(counters_a.keys() | counters_b.keys()):
            metric, labels = key
            if labels:
                label_text = ",".join(f"{k}={json.dumps(v)}" for k, v in labels)
                metric = f"{metric}{{{label_text}}}"
            va = format_counter(counters_a.get(key))
            vb = format_counter(counters_b.get(key))
            print(f"{'vLLM':<8}  {va:>14}  {vb:>14}  {'':>9}  {metric}")
