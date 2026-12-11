# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Common utilities for attention benchmarking."""

import csv
import gc
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from batch_spec import get_batch_type, parse_batch_spec
from rich.console import Console
from rich.table import Table

from vllm.triton_utils import triton
from vllm.v1.attention.backends.mla.sparse_utils import SparseMLAPrefillRoute


def batch_spec_sort_key(spec: str) -> tuple[int, int, int]:
    """Extract sorting key from batch spec: (batch_size, max_q_len, max_kv_len).

    This ensures results are sorted by batch size first, then query length,
    then sequence length, rather than alphabetically.
    """
    try:
        requests = parse_batch_spec(spec)
        batch_size = len(requests)
        max_q_len = max(r.q_len for r in requests) if requests else 0
        max_kv_len = max(r.kv_len for r in requests) if requests else 0
        return (batch_size, max_q_len, max_kv_len)
    except Exception:
        # Fallback for unparsable specs
        return (0, 0, 0)


def run_do_bench(
    benchmark_fn,
    use_cuda_graphs: bool,
    warmup_ms: int | None = None,
) -> list[float]:
    kwargs: dict[str, Any] = {"return_mode": "all"}
    if use_cuda_graphs:
        result = triton.testing.do_bench_cudagraph(benchmark_fn, **kwargs)
        gc.collect()
        torch.accelerator.empty_cache()
    else:
        if warmup_ms is not None:
            kwargs["warmup"] = warmup_ms
        result = triton.testing.do_bench(benchmark_fn, **kwargs)
    torch.accelerator.synchronize()
    return result


def run_ncu_profile(benchmark_fn) -> None:
    benchmark_fn()
    torch.accelerator.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    benchmark_fn()
    torch.accelerator.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


# Mock classes for vLLM attention infrastructure


class MockHfConfig:
    """Mock HuggingFace config that satisfies vLLM's requirements."""

    def __init__(self, mla_dims: dict, index_topk: int | None = None):
        self.num_attention_heads = mla_dims["num_q_heads"]
        self.num_key_value_heads = mla_dims["num_kv_heads"]
        self.hidden_size = mla_dims["head_dim"] * mla_dims["num_q_heads"]
        self.model_type = "deepseek_v2"
        self.is_encoder_decoder = False
        self.kv_lora_rank = mla_dims["kv_lora_rank"]
        self.qk_nope_head_dim = mla_dims["qk_nope_head_dim"]
        self.qk_rope_head_dim = mla_dims["qk_rope_head_dim"]
        self.v_head_dim = mla_dims["v_head_dim"]
        self.qk_head_dim = mla_dims["qk_nope_head_dim"] + mla_dims["qk_rope_head_dim"]
        if index_topk is not None:
            self.index_topk = index_topk

    def get_text_config(self):
        return self


# Import AttentionLayerBase at module level to avoid circular dependencies
try:
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
except ImportError:
    AttentionLayerBase = object  # Fallback


class MockIndexer:
    """Mock Indexer for sparse MLA backends.

    Provides topk_indices_buffer that sparse MLA backends use to determine
    which KV cache slots to attend to for each token.
    """

    def __init__(
        self,
        max_num_tokens: int,
        topk_tokens: int,
        device: torch.device,
    ):
        self.topk_tokens = topk_tokens
        self.topk_indices_buffer = torch.zeros(
            (max_num_tokens, topk_tokens),
            dtype=torch.int32,
            device=device,
        )

    def fill_random_indices(self, num_tokens: int, max_kv_len: int):
        """Fill topk_indices_buffer with random valid indices for benchmarking."""
        indices = torch.randint(
            0,
            max_kv_len,
            (num_tokens, self.topk_tokens),
            dtype=torch.int32,
            device=self.topk_indices_buffer.device,
        )
        self.topk_indices_buffer[:num_tokens] = indices

    def fill_indices(
        self,
        num_tokens: int,
        max_kv_len: int,
        pattern: str = "random",
        requests: Sequence[Any] | None = None,
    ):
        if pattern == "random":
            self.fill_random_indices(num_tokens, max_kv_len)
            return
        if pattern == "prefix":
            indices = torch.arange(
                self.topk_tokens,
                dtype=torch.int32,
                device=self.topk_indices_buffer.device,
            )
            indices = (indices % max_kv_len).expand(num_tokens, -1)
            self.topk_indices_buffer[:num_tokens] = indices
            return
        if pattern == "sliding_window":
            if requests is None:
                start = max(max_kv_len - self.topk_tokens, 0)
                indices = torch.arange(
                    start,
                    start + self.topk_tokens,
                    dtype=torch.int32,
                    device=self.topk_indices_buffer.device,
                )
                indices = indices.clamp(max=max_kv_len - 1).expand(num_tokens, -1)
                self.topk_indices_buffer[:num_tokens] = indices
                return

            rows = []
            offsets = torch.arange(
                self.topk_tokens,
                dtype=torch.int32,
                device=self.topk_indices_buffer.device,
            ) - (self.topk_tokens - 1)
            for request in requests:
                q_len = request.q_len
                kv_len = request.kv_len
                context_len = kv_len - q_len
                positions = torch.arange(
                    context_len,
                    kv_len,
                    dtype=torch.int32,
                    device=self.topk_indices_buffer.device,
                )
                row_indices = positions[:, None] + offsets[None, :]
                rows.append(row_indices.clamp(min=0, max=kv_len - 1))
            self.topk_indices_buffer[:num_tokens] = torch.cat(rows, dim=0)
            return
        if pattern in ("ramp", "one"):
            # Variable valid-key counts: token t attends min(t + 1, topk) keys
            # for "ramp", or exactly one key for "one". Other slots are -1.
            device = self.topk_indices_buffer.device
            counts = (
                torch.arange(
                    1, num_tokens + 1, device=device, dtype=torch.int32
                ).clamp_(max=self.topk_tokens)
                if pattern == "ramp"
                else torch.ones(num_tokens, device=device, dtype=torch.int32)
            )
            indices = torch.randint(
                0,
                max_kv_len,
                (num_tokens, self.topk_tokens),
                dtype=torch.int32,
                device=device,
            )
            indices.masked_fill_(
                torch.arange(self.topk_tokens, device=device)[None, :]
                >= counts[:, None],
                -1,
            )
            self.topk_indices_buffer[:num_tokens] = indices
            return
        raise ValueError(f"Unknown sparse MLA topk pattern: {pattern}")


class MockLayer(AttentionLayerBase):
    """Mock attention layer with scale parameters and impl.

    Inherits from AttentionLayerBase so it passes isinstance checks
    in get_layers_from_vllm_config when FlashInfer prefill is enabled.
    """

    def __init__(
        self, device: torch.device, impl=None, kv_cache_spec=None, attn_backend=None
    ):
        # Don't call super().__init__() as AttentionLayerBase doesn't have __init__
        self._k_scale = torch.tensor(1.0, device=device)
        self._v_scale = torch.tensor(1.0, device=device)
        self._q_scale = torch.tensor(1.0, device=device)
        # Scalar floats for kernels that need them
        self._k_scale_float = float(self._k_scale.item())
        self._v_scale_float = float(self._v_scale.item())
        self._q_scale_float = float(self._q_scale.item())
        # AttentionImpl for metadata builders to query
        self.impl = impl
        # KV cache spec for get_kv_cache_config
        self._kv_cache_spec = kv_cache_spec
        self._attn_backend = attn_backend

    def get_attn_backend(self):
        """Get the attention backend class (required by AttentionLayerBase)."""
        return self._attn_backend

    def get_kv_cache_config(self, vllm_config=None):
        """Get the KV cache config (required by AttentionLayerBase)."""
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

        return FullAttentionManager.layer_config(self._kv_cache_spec)


@dataclass(slots=True)
class ParameterSweep:
    """Configuration for sweeping a backend parameter."""

    param_name: str  # Name of the backend parameter to sweep
    values: list[Any]  # List of values to test
    include_auto: bool = False  # Also test with param unset (auto mode)
    label_format: str = "{backend}_{param_name}_{value}"  # Result label template

    def get_label(self, backend: str, value: Any) -> str:
        """Generate a label for a specific parameter value."""
        return self.label_format.format(
            backend=backend, param_name=self.param_name, value=value
        )


@dataclass(slots=True)
class ModelParameterSweep:
    """Configuration for sweeping model configuration parameter(s).

    Supports two modes:
    - Single param: param_name="head_dim", values=[128, 256, 512]
    - Multi param: values=[{head_dim: 192, v_head_dim: 128}, {head_dim: 256}]
      When values are dicts, each dict's keys are applied as config overrides.
    """

    param_name: str | None = None
    values: list[Any] | None = None
    label_format: str = "{backend}_{param_name}_{value}"

    def get_label(self, backend: str, value: Any) -> str:
        """Generate a label for a specific parameter value."""
        if isinstance(value, dict):
            return self.label_format.format(
                backend=backend, param_name=self.param_name, value=value, **value
            )
        return self.label_format.format(
            backend=backend, param_name=self.param_name, value=value
        )

    def apply(self, config_args: dict, value: Any) -> None:
        """Apply a sweep value to config args."""
        if isinstance(value, dict):
            config_args.update(value)
        elif self.param_name is not None:
            config_args[self.param_name] = value
        else:
            raise ValueError("param_name must be set if sweep values are not dicts")


@dataclass(slots=True)
class BenchmarkConfig:
    """Configuration for a single benchmark run."""

    backend: str
    batch_spec: str
    num_layers: int
    head_dim: int
    num_q_heads: int
    num_kv_heads: int
    block_size: int
    device: str
    max_model_len: int | None = None
    dtype: torch.dtype = torch.float16
    profile_memory: bool = False
    use_cuda_graphs: bool = True
    ncu_profile: bool = False
    torch_profile: bool = False
    torch_profile_dir: str | None = None
    torch_profile_iters: int = 3
    warmup_ms: int | None = None

    # Any CacheDType: "auto", "fp8", "int8_per_token_head", ...
    kv_cache_dtype: str = "auto"
    # Model whose config the backend sees (dtype, rotary dims, ...)
    model: str = "meta-llama/Meta-Llama-3-8B"

    # MLA-specific
    prefill_backend: str | None = None
    kv_lora_rank: int | None = None
    qk_nope_head_dim: int | None = None
    qk_rope_head_dim: int | None = None
    v_head_dim: int | None = None

    # Backend-specific tuning
    num_kv_splits: int | None = None  # CUTLASS MLA
    reorder_batch_threshold: int | None = None  # FlashAttn MLA, FlashMLA
    sparse_mla_route: SparseMLAPrefillRoute | None = None
    sparse_mla_dense_mha_max_seq_len: int | None = None
    sparse_mla_masked_mha_max_seq_len: int | None = None
    # "random", "prefix", "sliding_window", "ramp", "one"
    sparse_mla_topk_pattern: str = "random"
    num_splits: int | None = None  # FlashAttention split-K (0=auto, 1=disabled)
    # Sparse MLA top-k width. None keeps the runner default (2048). The padded
    # FlashMLA baseline requires a multiple of 128.
    index_topk: int | None = None
    # Force the FlashMLA sparse small-head kernel for A/B benchmarking:
    # "native" always uses the ETAP kernel, "padded" always pads to 64 heads.
    flashmla_small_head_kernel: str | None = None


@dataclass(slots=True)
class BenchmarkResult:
    """Results from a single benchmark run."""

    config: BenchmarkConfig
    mean_time: float  # seconds
    median_time: float  # seconds
    std_time: float  # seconds
    min_time: float  # seconds
    max_time: float  # seconds
    throughput_tokens_per_sec: float | None = None
    memory_allocated_mb: float | None = None
    memory_reserved_mb: float | None = None
    error: str | None = None
    actual_sparse_mla_route: SparseMLAPrefillRoute | None = None

    @property
    def success(self) -> bool:
        """Whether benchmark completed successfully."""
        return self.error is None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "config": asdict(self.config),
            "mean_time": self.mean_time,
            "median_time": self.median_time,
            "std_time": self.std_time,
            "min_time": self.min_time,
            "max_time": self.max_time,
            "throughput_tokens_per_sec": self.throughput_tokens_per_sec,
            "memory_allocated_mb": self.memory_allocated_mb,
            "memory_reserved_mb": self.memory_reserved_mb,
            "error": self.error,
            "actual_sparse_mla_route": (
                self.actual_sparse_mla_route.name
                if self.actual_sparse_mla_route is not None
                else None
            ),
        }


class ResultsFormatter:
    """Format and display benchmark results."""

    def __init__(self, console: Console | None = None):
        self.console = console or Console()

    def print_table(
        self,
        results: list[BenchmarkResult],
        backends: list[str],
        compare_to_fastest: bool = True,
    ):
        """Print results as a rich table.

        Args:
            results: List of BenchmarkResult
            backends: List of backend names being compared
            compare_to_fastest: Show percentage comparison to fastest

        """
        # Group by batch spec, preserving first-occurrence order
        by_spec = {}
        specs_order = []
        for r in results:
            spec = r.config.batch_spec
            if spec not in by_spec:
                by_spec[spec] = {}
                specs_order.append(spec)
            by_spec[spec][r.config.backend] = r

        # Sort specs by (batch_size, q_len, kv_len) instead of alphabetically
        specs_order = sorted(by_spec.keys(), key=batch_spec_sort_key)

        # Create shortened backend names for display
        def shorten_backend_name(name: str) -> str:
            """Shorten long backend names for table display."""
            # Remove common prefixes
            name = name.replace("flashattn_mla", "famla")
            name = name.replace("flashinfer_mla", "fimla")
            name = name.replace("flashmla", "fmla")
            name = name.replace("cutlass_mla", "cmla")
            name = name.replace("numsplits", "ns")
            return name

        table = Table(title="Attention Benchmark Results")
        table.add_column("Batch\nSpec", no_wrap=True)
        table.add_column("Type", no_wrap=True)
        table.add_column("Batch\nSize", justify="right", no_wrap=True)

        multi = len(backends) > 1
        for backend in backends:
            short_name = shorten_backend_name(backend)
            # Time column
            col_time = f"{short_name}\nTime (s)"
            table.add_column(col_time, justify="right", no_wrap=False)
            if multi and compare_to_fastest:
                # Relative performance column
                col_rel = f"{short_name}\nvs Best"
                table.add_column(col_rel, justify="right", no_wrap=False)

        # Add rows
        for spec in specs_order:
            spec_results = by_spec[spec]
            times = {b: r.mean_time for b, r in spec_results.items() if r.success}
            best_time = min(times.values()) if times else 0.0

            batch_type = get_batch_type(spec)
            batch_size = len(parse_batch_spec(spec))
            row = [spec, batch_type, str(batch_size)]
            for backend in backends:
                if backend in spec_results:
                    r = spec_results[backend]
                    if r.success:
                        timing = f"{r.mean_time:.6f}"
                        if r.actual_sparse_mla_route is not None:
                            timing += f"\n{r.actual_sparse_mla_route.name}"
                        row.append(timing)
                        if multi and compare_to_fastest:
                            pct = (
                                (r.mean_time / best_time * 100) if best_time > 0 else 0
                            )
                            pct_str = f"{pct:.1f}%"
                            if r.mean_time == best_time:
                                pct_str = f"[bold green]{pct_str}[/]"
                            row.append(pct_str)
                    else:
                        row.append("[red]ERROR[/]")
                        if multi and compare_to_fastest:
                            row.append("-")
                else:
                    row.append("-")
                    if multi and compare_to_fastest:
                        row.append("-")

            table.add_row(*row)

        self.console.print(table)

    def save_csv(self, results: list[BenchmarkResult], path: str):
        """Save results to CSV file."""
        if not results:
            return

        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "backend",
                    "batch_spec",
                    "num_layers",
                    "kv_cache_dtype",
                    "actual_sparse_mla_route",
                    "mean_time",
                    "std_time",
                    "throughput",
                    "memory_mb",
                ],
            )
            writer.writeheader()
            for r in results:
                writer.writerow(
                    {
                        "backend": r.config.backend,
                        "batch_spec": r.config.batch_spec,
                        "num_layers": r.config.num_layers,
                        "kv_cache_dtype": r.config.kv_cache_dtype,
                        "actual_sparse_mla_route": (
                            r.actual_sparse_mla_route.name
                            if r.actual_sparse_mla_route is not None
                            else ""
                        ),
                        "mean_time": r.mean_time,
                        "std_time": r.std_time,
                        "throughput": r.throughput_tokens_per_sec or 0,
                        "memory_mb": r.memory_allocated_mb or 0,
                    }
                )

        self.console.print(f"[green]Saved CSV results to {path}[/]")

    def save_json(self, results: list[BenchmarkResult], path: str):
        """Save results to JSON file."""
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)

        data = [r.to_dict() for r in results]
        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)

        self.console.print(f"[green]Saved JSON results to {path}[/]")


def setup_mla_dims(model_name: str = "deepseek-v3") -> dict:
    """Get MLA dimensions for known models.

    Args:
        model_name: Model identifier

    Returns:
        Dict with MLA dimension configuration

    """
    configs = {
        "deepseek-v2": {
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "num_q_heads": 128,
            "num_kv_heads": 1,
            "head_dim": 576,
        },
        "deepseek-v3": {
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "num_q_heads": 128,
            "num_kv_heads": 1,
            "head_dim": 576,
        },
        "deepseek-v2-lite": {
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "num_q_heads": 16,
            "num_kv_heads": 1,
            "head_dim": 576,
        },
    }

    if model_name not in configs:
        raise ValueError(
            f"Unknown model '{model_name}'. Known models: {list(configs.keys())}"
        )

    return configs[model_name]


def get_attention_scale(head_dim: int) -> float:
    """Compute attention scale factor (1/sqrt(d))."""
    return 1.0 / math.sqrt(head_dim)


def is_mla_backend(backend: str) -> bool:
    """Check if backend is an MLA backend using the AttentionBackendEnum.

    Args:
        backend: Backend name matching AttentionBackendEnum exactly
        (e.g., "FLASHMLA_SPARSE")

    Returns:
        True if the backend is an MLA backend, False otherwise

    """
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    try:
        backend_enum = AttentionBackendEnum[backend]
        backend_class = backend_enum.get_class()
        return backend_class.is_mla()
    except (KeyError, ValueError, ImportError, AttributeError):
        return False
