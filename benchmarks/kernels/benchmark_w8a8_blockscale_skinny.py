# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1151 FP8 blockscale GEMM benchmark.

Extends the original graph-replay microbenchmark with:

- direct AITER vs production-AUTO / native-default comparisons
- provider-selected AUTO / upstream-AUTO / explicit-AITER comparisons
- isolated mode
- rotating-weight mode
- memory-contention mode
- compute-contention mode
"""

import argparse
import csv
import json
import math
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import torch

import vllm._custom_ops as ops
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.kernels.linear import (
    RocmGfx1151SkinnyFp8BlockScaledMMKernel,
    init_fp8_linear_kernel,
)
from vllm.model_executor.kernels.linear.fp8.rocm_gfx1151 import (
    _MAX_M,
    _select_native_launch_config,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
    kFp8Static128BlockSym,
)
from vllm.platforms.rocm import on_gfx1151

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - benchmark-only dependency
    triton = None
    tl = None

CANDIDATE_M = (1, 2, 3, 4, 5, 6, 7, 8)
DEFAULT_M = [1, 2, 3, 4, 5, 6, 7, 8]
DEFAULT_N = [1536, 4096]
DEFAULT_K = [1024, 2048, 4096, 8192]
MEMORY_STRESSOR_ELEMENTS = 4 * 1024 * 1024
COMPUTE_STRESSOR_ELEMENTS = 1 * 1024 * 1024
DEFAULT_BLOCK = 1024
DEFAULT_NUM_WARPS = 4


@dataclass(frozen=True)
class CandidateConfig:
    candidate_id: str
    waves: int
    y_tile: int
    k_waves: int
    staging: str


_CANDIDATE_REGISTRY: dict[str, CandidateConfig] = {
    "T0": CandidateConfig("T0", waves=16, y_tile=2, k_waves=1, staging="packed-fp8"),
    "T1": CandidateConfig("T1", waves=8, y_tile=2, k_waves=1, staging="packed-fp8"),
    "T2": CandidateConfig("T2", waves=8, y_tile=4, k_waves=1, staging="packed-fp8"),
    "T3": CandidateConfig("T3", waves=4, y_tile=4, k_waves=1, staging="packed-fp8"),
    "T4": CandidateConfig(
        "T4", waves=16, y_tile=2, k_waves=1, staging="preconverted-bf16"
    ),
    "T5": CandidateConfig(
        "T5", waves=8, y_tile=2, k_waves=1, staging="preconverted-bf16"
    ),
    "T6": CandidateConfig(
        "T6", waves=8, y_tile=4, k_waves=1, staging="preconverted-bf16"
    ),
    "T7": CandidateConfig(
        "T7", waves=4, y_tile=4, k_waves=1, staging="preconverted-bf16"
    ),
    "T8": CandidateConfig("T8", waves=8, y_tile=2, k_waves=1, staging="direct"),
    "T9": CandidateConfig("T9", waves=8, y_tile=4, k_waves=1, staging="direct"),
    "S1": CandidateConfig("S1", waves=8, y_tile=2, k_waves=2, staging="default"),
    "S2": CandidateConfig("S2", waves=8, y_tile=2, k_waves=4, staging="default"),
    "S3": CandidateConfig("S3", waves=16, y_tile=2, k_waves=2, staging="default"),
}


if triton is not None:

    @triton.jit
    def _memory_stressor(
        A,
        B,
        C,
        N,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        programs = tl.num_programs(0)
        for start in range(pid * BLOCK, N, programs * BLOCK):
            offsets = start + tl.arange(0, BLOCK)
            mask = offsets < N
            a = tl.load(A + offsets, mask=mask, other=0.0)
            b = tl.load(B + offsets, mask=mask, other=0.0)
            tl.store(C + offsets, a + b, mask=mask)

    @triton.jit
    def _compute_stressor(
        X,
        Y,
        N,
        BLOCK: tl.constexpr,
        ITERS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        programs = tl.num_programs(0)
        for start in range(pid * BLOCK, N, programs * BLOCK):
            offsets = start + tl.arange(0, BLOCK)
            mask = offsets < N
            x = tl.load(X + offsets, mask=mask, other=0.0)
            acc0 = x
            acc1 = x + 0.1
            acc2 = x + 0.2
            acc3 = x + 0.3
            for _ in range(ITERS):
                acc0 = tl.fma(acc0, 0.99991, 0.00013)
                acc1 = tl.fma(acc1, 0.99992, 0.00014)
                acc2 = tl.fma(acc2, 0.99993, 0.00015)
                acc3 = tl.fma(acc3, 0.99994, 0.00016)
            result = acc0 + acc1 + acc2 + acc3
            tl.store(Y + offsets, result, mask=mask)


def _fp8_dtype() -> torch.dtype:
    return torch.float8_e4m3fn


def make_case(m: int, n: int, pad_cols: int, k: int):
    dtype = _fp8_dtype()
    a_f32 = torch.randn((m, k), device="cuda", dtype=torch.float32) * 0.1
    w_f32 = torch.randn((n, k), device="cuda", dtype=torch.float32) * 0.1
    a_scale = (
        torch.rand((m, k // 128), device="cuda", dtype=torch.float32) * 0.05 + 0.01
    )
    w_scale = (
        torch.rand((n // 128, k // 128), device="cuda", dtype=torch.float32) * 0.05
        + 0.01
    )

    a = torch.clamp(a_f32 / a_scale.repeat_interleave(128, dim=1), -200.0, 200.0).to(
        dtype
    )
    w = torch.clamp(
        w_f32 / w_scale.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1),
        -200.0,
        200.0,
    ).to(dtype)

    weight = w.contiguous()
    if pad_cols:
        weight = torch.nn.functional.pad(weight, (0, pad_cols))[:, :k]
    assert weight.stride() == (k + pad_cols, 1)
    return a.contiguous(), weight, a_scale.contiguous(), w_scale.contiguous()


def make_weight_pool(
    m: int,
    n: int,
    k: int,
    pad_cols: int,
    pool_mib: int,
):
    weight_bytes = n * (k + pad_cols)
    num_cases = max(1, math.ceil(pool_mib * 1024**2 / weight_bytes))
    return [make_case(m, n, pad_cols, k) for _ in range(num_cases)]


def capture_calls(calls: list[Callable[[], object]]) -> torch.cuda.CUDAGraph:
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for fn in calls:
            fn()
    return graph


def bench_graph_calls(calls: list[Callable[[], object]], *, replays: int) -> float:
    """Return average device time per captured call in microseconds."""
    warmup_stream = torch.cuda.Stream()
    warmup_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup_stream):
        for _ in range(3):
            for fn in calls:
                fn()
    torch.cuda.current_stream().wait_stream(warmup_stream)
    torch.accelerator.synchronize()

    graph = capture_calls(calls)
    for _ in range(3):
        graph.replay()
    torch.accelerator.synchronize()

    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) * 1000 / (len(calls) * replays)


def bench_graph(fn: Callable[[], object], *, graph_calls: int, replays: int) -> float:
    return bench_graph_calls([fn] * graph_calls, replays=replays)


def make_provider_call(
    provider: str,
    case: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    cu_count: int,
    *,
    configured_launch: dict[str, int | str | bool] | None = None,
) -> Callable[[], torch.Tensor]:
    a, w, a_scale, w_scale = case
    if provider == "aiter":

        def native_aiter():
            return rocm_aiter_ops.triton_gemm_a8w8_blockscale(
                a,
                w,
                a_scale,
                w_scale,
                [128, 128],
                output_dtype=torch.bfloat16,
            )

        return native_aiter

    if provider == "skinny":

        def skinny():
            if configured_launch is None:
                return ops.wvSplitKQBlockScale(w, a, a_scale, w_scale, cu_count)
            return ops.wvSplitKQBlockScaleConfigured(
                w,
                a,
                a_scale,
                w_scale,
                cu_count,
                waves=int(configured_launch["waves"]),
                y_tile=int(configured_launch["y_tile"]),
                k_waves=int(configured_launch["k_waves"]),
                grid_size=int(configured_launch["grid_size"]),
                staging=str(configured_launch["staging"]),
                pipeline=bool(configured_launch["pipeline"]),
            )

        return skinny

    raise ValueError(f"unknown provider: {provider}")


Case = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]

_PROVIDER_CANDIDATE_IDS = (
    "PROVIDER_UPSTREAM_AUTO",
    "PROVIDER_AUTO",
    "PROVIDER_AITER",
)
_PROVIDER_BASELINE_ID = _PROVIDER_CANDIDATE_IDS[0]
_PROVIDER_CANDIDATES = frozenset(_PROVIDER_CANDIDATE_IDS)


@dataclass(frozen=True)
class DispatchSpec:
    candidate_id: str
    dispatch_path: str
    selected_kernel: str | None
    linear_backend: str | None
    skinny_enabled: bool | None
    waves: int | None
    y_tile: int | None
    k_waves: int | None
    staging: str | None
    call_factory: Callable[[Case], Callable[[], torch.Tensor]] | None


@dataclass(frozen=True)
class MeasurementContext:
    baseline_dispatch: DispatchSpec
    baseline_fn: Callable[[], torch.Tensor]
    captured_calls: int
    baseline_calls: list[Callable[[], torch.Tensor]] | None = None
    rotating_pool: list[Case] | None = None
    stressor_fn: Callable[[], None] | None = None
    stressor_us: float | None = None
    stressor_repeat: int | None = None


def _mean_us(measure: Callable[[], float], rounds: int) -> tuple[float, list[float]]:
    samples = [measure() for _ in range(rounds)]
    return sum(samples) / len(samples), samples


def _json_samples(samples: list[float] | None) -> str | None:
    if samples is None:
        return None
    return json.dumps([round(sample, 4) for sample in samples])


def _is_provider_candidate(candidate_id: str) -> bool:
    return candidate_id in _PROVIDER_CANDIDATES


def _is_native_direct_candidate(candidate_id: str) -> bool:
    return (
        candidate_id == "AUTO"
        or candidate_id == "NATIVE_DEFAULT"
        or candidate_id == "MANUAL"
        or candidate_id in _CANDIDATE_REGISTRY
    )


def _provider_dispatch_settings(candidate_id: str) -> tuple[str, bool | None]:
    if candidate_id == "PROVIDER_AUTO":
        return "auto", True
    if candidate_id == _PROVIDER_BASELINE_ID:
        return "auto", False
    if candidate_id == "PROVIDER_AITER":
        return "aiter", None
    raise ValueError(f"unknown provider candidate: {candidate_id}")


def _provider_kernel_config(backend: str) -> KernelConfig:
    if backend == "auto":
        return KernelConfig(linear_backend="auto")
    return KernelConfig(
        linear_backend="auto",
        linear_backend_per_quant={"fp8_block_w8a8": backend},
    )


def _placeholder_provider_dispatch(candidate_id: str) -> DispatchSpec:
    backend, skinny_enabled = _provider_dispatch_settings(candidate_id)
    return DispatchSpec(
        candidate_id=candidate_id,
        dispatch_path="provider_selected",
        selected_kernel=None,
        linear_backend=backend,
        skinny_enabled=skinny_enabled,
        waves=None,
        y_tile=None,
        k_waves=None,
        staging=None,
        call_factory=None,
    )


def _make_provider_dispatch_spec(candidate_id: str, base_case: Case) -> DispatchSpec:
    backend, skinny_enabled = _provider_dispatch_settings(candidate_id)
    config = VllmConfig(kernel_config=_provider_kernel_config(backend))
    weight = base_case[1]
    with ExitStack() as stack:
        if skinny_enabled is False:
            stack.enter_context(
                patch.object(
                    RocmGfx1151SkinnyFp8BlockScaledMMKernel,
                    "is_supported",
                    return_value=(
                        False,
                        "disabled for upstream-provider baseline attribution",
                    ),
                )
            )
        stack.enter_context(set_current_vllm_config(config))
        kernel = init_fp8_linear_kernel(
            activation_quant_key=kFp8Dynamic128Sym,
            weight_quant_key=kFp8Static128BlockSym,
            input_dtype=torch.bfloat16,
            out_dtype=torch.bfloat16,
            weight_shape=(weight.shape[0], weight.shape[1]),
            module_name=f"benchmark:{candidate_id.lower()}",
        )

    if (
        skinny_enabled is False
        and type(kernel) is RocmGfx1151SkinnyFp8BlockScaledMMKernel
    ):
        raise RuntimeError(
            "provider baseline disabled skinny during selection, but the selector "
            "still instantiated RocmGfx1151SkinnyFp8BlockScaledMMKernel"
        )

    def call_factory(case: Case, kernel=kernel) -> Callable[[], torch.Tensor]:
        a, w, a_scale, w_scale = case

        def selected_kernel_call() -> torch.Tensor:
            return kernel.apply_block_scaled_mm(A=a, B=w, As=a_scale, Bs=w_scale)

        return selected_kernel_call

    return DispatchSpec(
        candidate_id=candidate_id,
        dispatch_path="provider_selected",
        selected_kernel=type(kernel).__name__,
        linear_backend=backend,
        skinny_enabled=skinny_enabled,
        waves=None,
        y_tile=None,
        k_waves=None,
        staging=None,
        call_factory=call_factory,
    )


def _make_direct_dispatch_spec(
    candidate_id: str,
    cu_count: int,
    *,
    candidate: CandidateConfig | None,
    configured_launch: dict[str, int | str | bool] | None = None,
    resolved_staging: str | None = None,
) -> DispatchSpec:
    if candidate_id == "AITER":
        return DispatchSpec(
            candidate_id=candidate_id,
            dispatch_path="direct_aiter",
            selected_kernel="rocm_aiter_ops.triton_gemm_a8w8_blockscale",
            linear_backend=None,
            skinny_enabled=None,
            waves=None,
            y_tile=None,
            k_waves=None,
            staging=None,
            call_factory=lambda case: make_provider_call("aiter", case, cu_count),
        )

    if candidate_id == "AUTO":
        dispatch_path = "production_auto"
    elif candidate is None:
        dispatch_path = "native_default"
    else:
        dispatch_path = "native_configured"
    selected_kernel = (
        "wvSplitKQBlockScale"
        if configured_launch is None or candidate_id == "AUTO"
        else "wvSplitKQBlockScaleConfigured"
    )
    return DispatchSpec(
        candidate_id=candidate_id,
        dispatch_path=dispatch_path,
        selected_kernel=selected_kernel,
        linear_backend=None,
        skinny_enabled=None,
        waves=(
            None
            if configured_launch is None
            else int(configured_launch["waves"])
            if candidate is None
            else candidate.waves
        ),
        y_tile=(
            None
            if configured_launch is None
            else int(configured_launch["y_tile"])
            if candidate is None
            else candidate.y_tile
        ),
        k_waves=(
            None
            if configured_launch is None
            else int(configured_launch["k_waves"])
            if candidate is None
            else candidate.k_waves
        ),
        staging=(
            None
            if configured_launch is None
            else str(configured_launch["staging"])
            if candidate is None
            else resolved_staging
        ),
        call_factory=lambda case: make_provider_call(
            "skinny",
            case,
            cu_count,
            configured_launch=None if candidate_id == "AUTO" else configured_launch,
        ),
    )


def _measure_baseline_dispatch(
    dispatch: DispatchSpec,
    base_case: Case,
    *,
    m: int,
    n: int,
    k: int,
    cu_count: int,
    aux_stream: torch.cuda.Stream,
    args: argparse.Namespace,
) -> tuple[float, list[float], MeasurementContext]:
    assert dispatch.call_factory is not None
    baseline_fn = dispatch.call_factory(base_case)
    captured_calls = args.graph_calls
    baseline_calls = None
    rotating_pool = None
    stressor_fn = None
    stressor_us = None
    stressor_repeat = None

    if args.mode == "isolated":
        baseline_us, baseline_samples = _mean_us(
            lambda baseline_fn=baseline_fn: bench_graph(
                baseline_fn,
                graph_calls=args.graph_calls,
                replays=args.replays,
            ),
            args.rounds,
        )
    elif args.mode == "rotating":
        rotating_pool = make_weight_pool(m, n, k, args.pad_cols, args.weight_pool_mib)
        baseline_calls = [dispatch.call_factory(case) for case in rotating_pool]
        captured_calls = len(baseline_calls)
        baseline_us, baseline_samples = _mean_us(
            lambda baseline_calls=baseline_calls: bench_graph_calls(
                baseline_calls,
                replays=args.replays,
            ),
            args.rounds,
        )
    else:
        isolated_baseline_us, _ = _mean_us(
            lambda baseline_fn=baseline_fn: bench_graph(
                baseline_fn,
                graph_calls=args.graph_calls,
                replays=args.replays,
            ),
            args.rounds,
        )
        if args.mode == "memory-contention":
            stressor_factory = lambda: make_memory_stressor(cu_count, args.contention)
        else:
            stressor_factory = lambda: make_compute_stressor(cu_count, args.contention)
        target_scale = 1.0 if args.contention == "moderate" else 1.5
        stressor_fn, stressor_us, stressor_repeat = calibrate_stressor(
            stressor_factory,
            target_us=isolated_baseline_us * target_scale,
            replays=args.replays,
        )

        def baseline_concurrent(
            baseline_fn=baseline_fn, stressor_fn=stressor_fn
        ) -> None:
            assert stressor_fn is not None
            concurrent_call(baseline_fn, stressor_fn, aux_stream)

        baseline_us, baseline_samples = _mean_us(
            lambda baseline_concurrent=baseline_concurrent: bench_graph(
                baseline_concurrent,
                graph_calls=args.graph_calls,
                replays=args.replays,
            ),
            args.rounds,
        )

    return (
        baseline_us,
        baseline_samples,
        MeasurementContext(
            baseline_dispatch=dispatch,
            baseline_fn=baseline_fn,
            captured_calls=captured_calls,
            baseline_calls=baseline_calls,
            rotating_pool=rotating_pool,
            stressor_fn=stressor_fn,
            stressor_us=stressor_us,
            stressor_repeat=stressor_repeat,
        ),
    )


def _measure_candidate_dispatch(
    dispatch: DispatchSpec,
    context: MeasurementContext,
    base_case: Case,
    *,
    aux_stream: torch.cuda.Stream,
    args: argparse.Namespace,
) -> tuple[float, list[float]]:
    assert dispatch.call_factory is not None
    candidate_fn = dispatch.call_factory(base_case)

    if args.mode == "isolated":
        torch.testing.assert_close(
            candidate_fn(), context.baseline_fn(), rtol=5e-2, atol=1e-1
        )
        return _mean_us(
            lambda candidate_fn=candidate_fn: bench_graph(
                candidate_fn,
                graph_calls=args.graph_calls,
                replays=args.replays,
            ),
            args.rounds,
        )

    if args.mode == "rotating":
        assert context.rotating_pool is not None
        assert context.baseline_calls is not None
        candidate_calls = [
            dispatch.call_factory(case) for case in context.rotating_pool
        ]
        torch.testing.assert_close(
            candidate_calls[0](), context.baseline_calls[0](), rtol=5e-2, atol=1e-1
        )
        return _mean_us(
            lambda candidate_calls=candidate_calls: bench_graph_calls(
                candidate_calls,
                replays=args.replays,
            ),
            args.rounds,
        )

    assert context.stressor_fn is not None
    torch.testing.assert_close(
        candidate_fn(), context.baseline_fn(), rtol=5e-2, atol=1e-1
    )

    def candidate_concurrent(
        candidate_fn=candidate_fn, stressor_fn=context.stressor_fn
    ) -> None:
        concurrent_call(candidate_fn, stressor_fn, aux_stream)

    return _mean_us(
        lambda candidate_concurrent=candidate_concurrent: bench_graph(
            candidate_concurrent,
            graph_calls=args.graph_calls,
            replays=args.replays,
        ),
        args.rounds,
    )


def _build_row(
    *,
    args: argparse.Namespace,
    base_case: Case,
    baseline_dispatch: DispatchSpec,
    candidate_dispatch: DispatchSpec,
    baseline_us: float | None,
    baseline_samples: list[float] | None,
    candidate_us: float | None,
    candidate_samples: list[float] | None,
    skip_reason: str | None,
    captured_calls: int,
    stressor_us: float | None,
    stressor_repeat: int | None,
) -> dict[str, object]:
    speedup = None
    candidate_faster = None
    if baseline_us is not None and candidate_us is not None:
        speedup = round(baseline_us / candidate_us, 4)
        candidate_faster = candidate_us < baseline_us

    return {
        "mode": args.mode,
        "comparison_group": (
            "provider"
            if baseline_dispatch.candidate_id == _PROVIDER_BASELINE_ID
            else "direct"
        ),
        "contention": args.contention,
        "baseline": baseline_dispatch.candidate_id,
        "candidate": candidate_dispatch.candidate_id,
        "baseline_dispatch_path": baseline_dispatch.dispatch_path,
        "candidate_dispatch_path": candidate_dispatch.dispatch_path,
        "baseline_selected_kernel": baseline_dispatch.selected_kernel,
        "candidate_selected_kernel": candidate_dispatch.selected_kernel,
        "baseline_linear_backend": baseline_dispatch.linear_backend,
        "candidate_linear_backend": candidate_dispatch.linear_backend,
        "baseline_skinny_enabled": baseline_dispatch.skinny_enabled,
        "candidate_skinny_enabled": candidate_dispatch.skinny_enabled,
        "waves": candidate_dispatch.waves,
        "y_tile": candidate_dispatch.y_tile,
        "k_waves": candidate_dispatch.k_waves,
        "staging": candidate_dispatch.staging,
        "pipeline": args.pipeline,
        "grid_pct": args.grid_pct,
        "grid_rounds": args.grid_rounds,
        "n": base_case[1].shape[0],
        "m": base_case[0].shape[0],
        "k": base_case[0].shape[1],
        "pad_cols": args.pad_cols,
        "weight_stride_n": base_case[1].stride(0),
        "captured_calls": captured_calls,
        "rounds": args.rounds,
        "baseline_us": None if baseline_us is None else round(baseline_us, 4),
        "candidate_us": None if candidate_us is None else round(candidate_us, 4),
        "baseline_samples_us": _json_samples(baseline_samples),
        "candidate_samples_us": _json_samples(candidate_samples),
        "speedup": speedup,
        "candidate_faster": candidate_faster,
        "skip_reason": skip_reason,
        "stressor_us": None if stressor_us is None else round(stressor_us, 4),
        "stressor_repeat": stressor_repeat,
    }


def _resolve_candidates(args: argparse.Namespace) -> list[str]:
    if args.candidate is not None:
        return args.candidate
    return ["AITER", "AUTO"]


def _resolve_manual_candidate(args: argparse.Namespace) -> CandidateConfig | None:
    if (
        args.waves is None
        and args.y_tile is None
        and args.k_waves is None
        and args.staging == "default"
    ):
        return None
    if args.waves is None or args.y_tile is None:
        raise ValueError("manual native tuning requires --waves and --y-tile")
    return CandidateConfig(
        candidate_id="MANUAL",
        waves=args.waves,
        y_tile=args.y_tile,
        k_waves=args.k_waves or 1,
        staging=args.staging,
    )


def activation_lds_bytes(staging: str, m: int, k: int) -> int:
    elements = m * k
    if staging == "direct":
        return 0
    if staging == "packed-fp8":
        return elements
    if staging == "preconverted-bf16":
        return elements * 2
    raise ValueError(f"unknown staging mode: {staging}")


def partial_lds_bytes(waves: int, k_waves: int, m: int, y_tile: int) -> int:
    if k_waves <= 1:
        return 0
    return waves * m * y_tile * 4


def total_lds_bytes(
    staging: str, *, waves: int, k_waves: int, m: int, k: int, y_tile: int
) -> int:
    return activation_lds_bytes(staging, m, k) + partial_lds_bytes(
        waves, k_waves, m, y_tile
    )


def balanced_grid(
    n: int, waves: int, y_tile: int, k_waves: int, rounds: int, launch_budget: int
) -> int:
    rows_per_group = (waves // k_waves) * y_tile
    tiles = (n + rows_per_group - 1) // rows_per_group
    groups = (tiles + rounds - 1) // rounds
    return min(launch_budget, max(1, groups))


def resolve_staging(
    candidate: CandidateConfig, *, m: int, k: int, lds_capacity: int
) -> str:
    if candidate.staging != "default":
        return candidate.staging
    for staging in ("preconverted-bf16", "packed-fp8", "direct"):
        if (
            total_lds_bytes(
                staging,
                waves=candidate.waves,
                k_waves=candidate.k_waves,
                m=m,
                k=k,
                y_tile=candidate.y_tile,
            )
            <= lds_capacity
        ):
            return staging
    return "direct"


def resolve_grid_size(
    *,
    n: int,
    candidate: CandidateConfig,
    launch_budget: int,
    grid_pct: int | None,
    grid_rounds: int | None,
) -> int:
    if grid_pct is not None:
        return max(1, (launch_budget * min(grid_pct, 100) + 99) // 100)
    if grid_rounds is not None:
        return balanced_grid(
            n,
            candidate.waves,
            candidate.y_tile,
            candidate.k_waves,
            grid_rounds,
            launch_budget,
        )
    return launch_budget


def make_memory_stressor(launch_budget: int, intensity: str) -> Callable[[], None]:
    if triton is None:
        raise RuntimeError("Triton is required for contention benchmark modes")

    a = torch.randn(MEMORY_STRESSOR_ELEMENTS, device="cuda", dtype=torch.float32)
    b = torch.randn_like(a)
    c = torch.empty_like(a)
    grid = launch_budget if intensity == "moderate" else launch_budget * 2
    grid = max(1, min(grid, math.ceil(MEMORY_STRESSOR_ELEMENTS / DEFAULT_BLOCK)))

    def single_call():
        _memory_stressor[(grid,)](
            a,
            b,
            c,
            MEMORY_STRESSOR_ELEMENTS,
            BLOCK=DEFAULT_BLOCK,
            num_warps=DEFAULT_NUM_WARPS,
        )

    return single_call


def make_compute_stressor(launch_budget: int, intensity: str) -> Callable[[], None]:
    if triton is None:
        raise RuntimeError("Triton is required for contention benchmark modes")

    x = torch.randn(COMPUTE_STRESSOR_ELEMENTS, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    grid = launch_budget if intensity == "moderate" else launch_budget * 2
    grid = max(1, min(grid, math.ceil(COMPUTE_STRESSOR_ELEMENTS / DEFAULT_BLOCK)))
    iters = 128 if intensity == "moderate" else 256

    def single_call():
        _compute_stressor[(grid,)](
            x,
            y,
            COMPUTE_STRESSOR_ELEMENTS,
            BLOCK=DEFAULT_BLOCK,
            ITERS=iters,
            num_warps=DEFAULT_NUM_WARPS,
        )

    return single_call


def calibrate_stressor(
    stressor_factory: Callable[[], Callable[[], None]],
    *,
    target_us: float,
    replays: int,
) -> tuple[Callable[[], None], float, int]:
    base = stressor_factory()
    base_us = bench_graph(base, graph_calls=1, replays=max(10, replays // 4))
    repeat = max(1, math.ceil(target_us / max(base_us, 1e-6)))

    def stressor():
        for _ in range(repeat):
            base()

    standalone_us = bench_graph(stressor, graph_calls=1, replays=max(10, replays // 4))
    return stressor, standalone_us, repeat


def concurrent_call(
    gemm_fn: Callable[[], object],
    stressor_fn: Callable[[], None],
    aux_stream: torch.cuda.Stream,
) -> None:
    main_stream = torch.cuda.current_stream()
    aux_stream.wait_stream(main_stream)
    with torch.cuda.stream(aux_stream):
        stressor_fn()
    gemm_fn()
    main_stream.wait_stream(aux_stream)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pad-cols", type=int, choices=(0, 256), default=256)
    parser.add_argument("--graph-calls", type=int, default=16)
    parser.add_argument("--replays", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument(
        "--mode",
        choices=("isolated", "rotating", "memory-contention", "compute-contention"),
        default="isolated",
    )
    parser.add_argument(
        "--m-values",
        type=int,
        nargs="+",
        default=DEFAULT_M,
    )
    parser.add_argument(
        "--n-values",
        type=int,
        nargs="+",
        default=DEFAULT_N,
    )
    parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=DEFAULT_K,
    )
    parser.add_argument(
        "--weight-pool-mib",
        type=int,
        default=128,
    )
    parser.add_argument(
        "--contention",
        choices=("moderate", "heavy"),
        default="moderate",
    )
    parser.add_argument(
        "--candidate",
        nargs="+",
        choices=(
            "AITER",
            "AUTO",
            "NATIVE_DEFAULT",
            *_PROVIDER_CANDIDATE_IDS,
            *tuple(_CANDIDATE_REGISTRY),
        ),
    )
    parser.add_argument("--waves", type=int, choices=(4, 8, 16))
    parser.add_argument("--y-tile", type=int, choices=(2, 4))
    parser.add_argument("--k-waves", type=int, choices=(1, 2, 4))
    parser.add_argument(
        "--staging",
        choices=("default", "packed-fp8", "preconverted-bf16", "direct"),
        default="default",
    )
    parser.add_argument("--grid-pct", type=int)
    parser.add_argument("--grid-rounds", type=int)
    parser.add_argument("--pipeline", action="store_true")
    args = parser.parse_args()

    if not on_gfx1151():
        raise RuntimeError("This benchmark is only for gfx1151")
    if args.graph_calls <= 0 or args.replays <= 0 or args.rounds <= 0:
        parser.error("graph-calls, replays and rounds must be positive")
    if args.grid_pct is not None and args.grid_rounds is not None:
        parser.error("grid-pct and grid-rounds are mutually exclusive")
    manual_override_requested = (
        any(
            value is not None
            for value in (
                args.waves,
                args.y_tile,
                args.k_waves,
                args.grid_pct,
                args.grid_rounds,
            )
        )
        or args.staging != "default"
    )
    if args.candidate is not None and manual_override_requested:
        parser.error("manual native tuning flags cannot be combined with --candidate")
    try:
        manual_candidate = _resolve_manual_candidate(args)
    except ValueError as error:
        parser.error(str(error))
    candidate_ids = _resolve_candidates(args)
    if args.candidate is None and manual_candidate is not None:
        candidate_ids = ["AITER", manual_candidate.candidate_id]

    device_props = torch.cuda.get_device_properties("cuda")
    cu = device_props.multi_processor_count
    lds_capacity = device_props.shared_memory_per_block
    rows = []
    aux_stream = torch.cuda.Stream()
    needs_provider_group = any(
        _is_provider_candidate(candidate_id) for candidate_id in candidate_ids
    )
    needs_direct_group = any(
        not _is_provider_candidate(candidate_id) for candidate_id in candidate_ids
    )

    for k in args.k_values:
        if k <= 0 or k % 128 != 0:
            parser.error("every k-value must be a positive multiple of 128")
    for n in args.n_values:
        if n <= 0 or n % 128 != 0:
            parser.error("every n-value must be a positive multiple of 128")

    for k in args.k_values:
        for n in args.n_values:
            for m in args.m_values:
                base_case = make_case(m, n, args.pad_cols, k)
                direct_baseline_dispatch = None
                direct_baseline_us = None
                direct_baseline_samples = None
                direct_context = None
                if needs_direct_group:
                    direct_baseline_dispatch = _make_direct_dispatch_spec(
                        "AITER",
                        cu,
                        candidate=None,
                    )
                    (
                        direct_baseline_us,
                        direct_baseline_samples,
                        direct_context,
                    ) = _measure_baseline_dispatch(
                        direct_baseline_dispatch,
                        base_case,
                        m=m,
                        n=n,
                        k=k,
                        cu_count=cu,
                        aux_stream=aux_stream,
                        args=args,
                    )

                provider_baseline_dispatch = _placeholder_provider_dispatch(
                    _PROVIDER_BASELINE_ID
                )
                provider_baseline_us = None
                provider_baseline_samples = None
                provider_context = None
                provider_baseline_error = None
                if needs_provider_group:
                    try:
                        provider_baseline_dispatch = _make_provider_dispatch_spec(
                            _PROVIDER_BASELINE_ID,
                            base_case,
                        )
                        (
                            provider_baseline_us,
                            provider_baseline_samples,
                            provider_context,
                        ) = _measure_baseline_dispatch(
                            provider_baseline_dispatch,
                            base_case,
                            m=m,
                            n=n,
                            k=k,
                            cu_count=cu,
                            aux_stream=aux_stream,
                            args=args,
                        )
                    except (RuntimeError, ValueError) as error:
                        provider_baseline_error = str(error)

                for candidate_id in candidate_ids:
                    if _is_provider_candidate(candidate_id):
                        baseline_dispatch = provider_baseline_dispatch
                        baseline_us = provider_baseline_us
                        baseline_samples = provider_baseline_samples
                        context = provider_context
                        baseline_error = provider_baseline_error
                    else:
                        assert direct_baseline_dispatch is not None
                        assert direct_baseline_us is not None
                        assert direct_baseline_samples is not None
                        assert direct_context is not None
                        baseline_dispatch = direct_baseline_dispatch
                        baseline_us = direct_baseline_us
                        baseline_samples = direct_baseline_samples
                        context = direct_context
                        baseline_error = None

                    if baseline_error is not None or context is None:
                        candidate_dispatch = (
                            _placeholder_provider_dispatch(candidate_id)
                            if _is_provider_candidate(candidate_id)
                            else _make_direct_dispatch_spec(
                                candidate_id,
                                cu,
                                candidate=None
                                if candidate_id == "AUTO"
                                else manual_candidate
                                if candidate_id == "MANUAL"
                                else _CANDIDATE_REGISTRY.get(candidate_id),
                            )
                        )
                        row = _build_row(
                            args=args,
                            base_case=base_case,
                            baseline_dispatch=baseline_dispatch,
                            candidate_dispatch=candidate_dispatch,
                            baseline_us=baseline_us,
                            baseline_samples=baseline_samples,
                            candidate_us=None,
                            candidate_samples=None,
                            skip_reason=f"baseline setup failed: {baseline_error}",
                            captured_calls=args.graph_calls,
                            stressor_us=None,
                            stressor_repeat=None,
                        )
                        rows.append(row)
                        print(json.dumps(row), flush=True)
                        continue

                    if candidate_id == baseline_dispatch.candidate_id:
                        row = _build_row(
                            args=args,
                            base_case=base_case,
                            baseline_dispatch=baseline_dispatch,
                            candidate_dispatch=baseline_dispatch,
                            baseline_us=baseline_us,
                            baseline_samples=baseline_samples,
                            candidate_us=baseline_us,
                            candidate_samples=baseline_samples,
                            skip_reason=None,
                            captured_calls=context.captured_calls,
                            stressor_us=context.stressor_us,
                            stressor_repeat=context.stressor_repeat,
                        )
                        rows.append(row)
                        print(json.dumps(row), flush=True)
                        continue

                    if _is_provider_candidate(candidate_id):
                        try:
                            candidate_dispatch = _make_provider_dispatch_spec(
                                candidate_id,
                                base_case,
                            )
                        except (RuntimeError, ValueError) as error:
                            candidate_dispatch = _placeholder_provider_dispatch(
                                candidate_id
                            )
                            row = _build_row(
                                args=args,
                                base_case=base_case,
                                baseline_dispatch=baseline_dispatch,
                                candidate_dispatch=candidate_dispatch,
                                baseline_us=baseline_us,
                                baseline_samples=baseline_samples,
                                candidate_us=None,
                                candidate_samples=None,
                                skip_reason=str(error),
                                captured_calls=context.captured_calls,
                                stressor_us=context.stressor_us,
                                stressor_repeat=context.stressor_repeat,
                            )
                            rows.append(row)
                            print(json.dumps(row), flush=True)
                            continue

                        candidate_us, candidate_samples = _measure_candidate_dispatch(
                            candidate_dispatch,
                            context,
                            base_case,
                            aux_stream=aux_stream,
                            args=args,
                        )
                        row = _build_row(
                            args=args,
                            base_case=base_case,
                            baseline_dispatch=baseline_dispatch,
                            candidate_dispatch=candidate_dispatch,
                            baseline_us=baseline_us,
                            baseline_samples=baseline_samples,
                            candidate_us=candidate_us,
                            candidate_samples=candidate_samples,
                            skip_reason=None,
                            captured_calls=context.captured_calls,
                            stressor_us=context.stressor_us,
                            stressor_repeat=context.stressor_repeat,
                        )
                        rows.append(row)
                        print(json.dumps(row), flush=True)
                        continue

                    if candidate_id == "AUTO":
                        if not 1 <= m <= _MAX_M:
                            candidate_dispatch = _make_direct_dispatch_spec(
                                candidate_id,
                                cu,
                                candidate=None,
                            )
                            row = _build_row(
                                args=args,
                                base_case=base_case,
                                baseline_dispatch=baseline_dispatch,
                                candidate_dispatch=candidate_dispatch,
                                baseline_us=baseline_us,
                                baseline_samples=baseline_samples,
                                candidate_us=None,
                                candidate_samples=None,
                                skip_reason=(
                                    "production AUTO selector supports M in [1,5]"
                                ),
                                captured_calls=context.captured_calls,
                                stressor_us=context.stressor_us,
                                stressor_repeat=context.stressor_repeat,
                            )
                            rows.append(row)
                            print(json.dumps(row), flush=True)
                            continue
                        configured_launch = _select_native_launch_config(
                            m=m,
                            n=n,
                            k=k,
                            launch_budget=cu,
                            lds_capacity=lds_capacity,
                        )
                        candidate_dispatch = _make_direct_dispatch_spec(
                            candidate_id,
                            cu,
                            candidate=None,
                            configured_launch=configured_launch,
                        )
                        candidate_us, candidate_samples = _measure_candidate_dispatch(
                            candidate_dispatch,
                            context,
                            base_case,
                            aux_stream=aux_stream,
                            args=args,
                        )
                        row = _build_row(
                            args=args,
                            base_case=base_case,
                            baseline_dispatch=baseline_dispatch,
                            candidate_dispatch=candidate_dispatch,
                            baseline_us=baseline_us,
                            baseline_samples=baseline_samples,
                            candidate_us=candidate_us,
                            candidate_samples=candidate_samples,
                            skip_reason=None,
                            captured_calls=context.captured_calls,
                            stressor_us=context.stressor_us,
                            stressor_repeat=context.stressor_repeat,
                        )
                        rows.append(row)
                        print(json.dumps(row), flush=True)
                        continue

                    if candidate_id == "NATIVE_DEFAULT":
                        candidate = None
                    elif candidate_id == "MANUAL":
                        candidate = manual_candidate
                    else:
                        candidate = _CANDIDATE_REGISTRY[candidate_id]

                    resolved_staging = (
                        None
                        if candidate is None
                        else resolve_staging(
                            candidate,
                            m=m,
                            k=k,
                            lds_capacity=lds_capacity,
                        )
                    )
                    candidate_dispatch = _make_direct_dispatch_spec(
                        candidate_id,
                        cu,
                        candidate=candidate,
                        resolved_staging=resolved_staging,
                    )

                    if (
                        _is_native_direct_candidate(candidate_id)
                        and m not in CANDIDATE_M
                    ):
                        row = _build_row(
                            args=args,
                            base_case=base_case,
                            baseline_dispatch=baseline_dispatch,
                            candidate_dispatch=candidate_dispatch,
                            baseline_us=baseline_us,
                            baseline_samples=baseline_samples,
                            candidate_us=None,
                            candidate_samples=None,
                            skip_reason="native kernel supports M in [1,8]",
                            captured_calls=context.captured_calls,
                            stressor_us=context.stressor_us,
                            stressor_repeat=context.stressor_repeat,
                        )
                        rows.append(row)
                        print(json.dumps(row), flush=True)
                        continue

                    if (
                        candidate is not None
                        and candidate.waves % candidate.k_waves != 0
                    ):
                        row = _build_row(
                            args=args,
                            base_case=base_case,
                            baseline_dispatch=baseline_dispatch,
                            candidate_dispatch=candidate_dispatch,
                            baseline_us=baseline_us,
                            baseline_samples=baseline_samples,
                            candidate_us=None,
                            candidate_samples=None,
                            skip_reason=(
                                f"k_waves={candidate.k_waves} does not divide "
                                f"waves={candidate.waves}"
                            ),
                            captured_calls=context.captured_calls,
                            stressor_us=context.stressor_us,
                            stressor_repeat=context.stressor_repeat,
                        )
                        rows.append(row)
                        print(json.dumps(row), flush=True)
                        continue

                    if candidate is not None and k // 128 < candidate.k_waves:
                        row = _build_row(
                            args=args,
                            base_case=base_case,
                            baseline_dispatch=baseline_dispatch,
                            candidate_dispatch=candidate_dispatch,
                            baseline_us=baseline_us,
                            baseline_samples=baseline_samples,
                            candidate_us=None,
                            candidate_samples=None,
                            skip_reason=(
                                f"k_waves={candidate.k_waves} exceeds available "
                                f"128-wide K groups for k={k}"
                            ),
                            captured_calls=context.captured_calls,
                            stressor_us=context.stressor_us,
                            stressor_repeat=context.stressor_repeat,
                        )
                        rows.append(row)
                        print(json.dumps(row), flush=True)
                        continue

                    configured_launch = None
                    if candidate is not None:
                        assert resolved_staging is not None
                        lds_bytes = total_lds_bytes(
                            resolved_staging,
                            waves=candidate.waves,
                            k_waves=candidate.k_waves,
                            m=m,
                            k=k,
                            y_tile=candidate.y_tile,
                        )
                        if lds_bytes > lds_capacity:
                            row = _build_row(
                                args=args,
                                base_case=base_case,
                                baseline_dispatch=baseline_dispatch,
                                candidate_dispatch=candidate_dispatch,
                                baseline_us=baseline_us,
                                baseline_samples=baseline_samples,
                                candidate_us=None,
                                candidate_samples=None,
                                skip_reason=(
                                    f"total LDS footprint {lds_bytes} exceeds device "
                                    f"limit {lds_capacity}"
                                ),
                                captured_calls=context.captured_calls,
                                stressor_us=context.stressor_us,
                                stressor_repeat=context.stressor_repeat,
                            )
                            rows.append(row)
                            print(json.dumps(row), flush=True)
                            continue

                        configured_launch = {
                            "waves": candidate.waves,
                            "y_tile": candidate.y_tile,
                            "k_waves": candidate.k_waves,
                            "grid_size": resolve_grid_size(
                                n=n,
                                candidate=candidate,
                                launch_budget=cu,
                                grid_pct=args.grid_pct,
                                grid_rounds=args.grid_rounds,
                            ),
                            "staging": resolved_staging,
                            "pipeline": args.pipeline,
                        }
                        candidate_dispatch = _make_direct_dispatch_spec(
                            candidate_id,
                            cu,
                            candidate=candidate,
                            configured_launch=configured_launch,
                            resolved_staging=resolved_staging,
                        )

                    candidate_us, candidate_samples = _measure_candidate_dispatch(
                        candidate_dispatch,
                        context,
                        base_case,
                        aux_stream=aux_stream,
                        args=args,
                    )
                    row = _build_row(
                        args=args,
                        base_case=base_case,
                        baseline_dispatch=baseline_dispatch,
                        candidate_dispatch=candidate_dispatch,
                        baseline_us=baseline_us,
                        baseline_samples=baseline_samples,
                        candidate_us=candidate_us,
                        candidate_samples=candidate_samples,
                        skip_reason=None,
                        captured_calls=context.captured_calls,
                        stressor_us=context.stressor_us,
                        stressor_repeat=context.stressor_repeat,
                    )
                    rows.append(row)
                    print(json.dumps(row), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
