# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1151 native-AITER vs skinny FP8 blockscale GEMM benchmark.

Extends the original graph-replay microbenchmark with:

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
from dataclasses import dataclass
from pathlib import Path

import torch

import vllm._custom_ops as ops
from vllm._aiter_ops import rocm_aiter_ops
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


def _mean_us(measure: Callable[[], float], rounds: int) -> tuple[float, list[float]]:
    samples = [measure() for _ in range(rounds)]
    return sum(samples) / len(samples), samples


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
        choices=("AITER", "AUTO", *tuple(_CANDIDATE_REGISTRY)),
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
                aiter_fn = make_provider_call("aiter", base_case, cu)
                captured_calls = args.graph_calls
                stressor_us = None
                stressor_repeat = None
                stressor_fn = None
                rotating_pool = None
                aiter_calls = None

                if args.mode == "isolated":
                    aiter_us, aiter_samples = _mean_us(
                        lambda aiter_fn=aiter_fn: bench_graph(
                            aiter_fn,
                            graph_calls=args.graph_calls,
                            replays=args.replays,
                        ),
                        args.rounds,
                    )
                elif args.mode == "rotating":
                    rotating_pool = make_weight_pool(
                        m, n, k, args.pad_cols, args.weight_pool_mib
                    )
                    aiter_calls = [
                        make_provider_call("aiter", case, cu) for case in rotating_pool
                    ]
                    captured_calls = len(aiter_calls)
                    aiter_us, aiter_samples = _mean_us(
                        lambda aiter_calls=aiter_calls: bench_graph_calls(
                            aiter_calls,
                            replays=args.replays,
                        ),
                        args.rounds,
                    )
                else:
                    isolated_aiter_us, _ = _mean_us(
                        lambda aiter_fn=aiter_fn: bench_graph(
                            aiter_fn,
                            graph_calls=args.graph_calls,
                            replays=args.replays,
                        ),
                        args.rounds,
                    )
                    if args.mode == "memory-contention":
                        stressor_factory = lambda: make_memory_stressor(
                            cu, args.contention
                        )
                    else:
                        stressor_factory = lambda: make_compute_stressor(
                            cu, args.contention
                        )
                    target_scale = 1.0 if args.contention == "moderate" else 1.5
                    stressor_fn, stressor_us, stressor_repeat = calibrate_stressor(
                        stressor_factory,
                        target_us=isolated_aiter_us * target_scale,
                        replays=args.replays,
                    )

                    def aiter_concurrent(aiter_fn=aiter_fn, stressor_fn=stressor_fn):
                        concurrent_call(aiter_fn, stressor_fn, aux_stream)

                    aiter_us, aiter_samples = _mean_us(
                        lambda aiter_concurrent=aiter_concurrent: bench_graph(
                            aiter_concurrent,
                            graph_calls=args.graph_calls,
                            replays=args.replays,
                        ),
                        args.rounds,
                    )

                reference = aiter_fn()
                for candidate_id in candidate_ids:
                    if candidate_id == "AITER":
                        row = {
                            "mode": args.mode,
                            "contention": args.contention,
                            "candidate": "AITER",
                            "provider": "aiter",
                            "waves": None,
                            "y_tile": None,
                            "k_waves": None,
                            "staging": None,
                            "pipeline": args.pipeline,
                            "grid_pct": args.grid_pct,
                            "grid_rounds": args.grid_rounds,
                            "n": n,
                            "m": m,
                            "k": k,
                            "pad_cols": args.pad_cols,
                            "weight_stride_n": base_case[1].stride(0),
                            "captured_calls": captured_calls,
                            "rounds": args.rounds,
                            "aiter_us": round(aiter_us, 4),
                            "candidate_us": round(aiter_us, 4),
                            "aiter_samples_us": json.dumps(
                                [round(sample, 4) for sample in aiter_samples]
                            ),
                            "candidate_samples_us": json.dumps(
                                [round(sample, 4) for sample in aiter_samples]
                            ),
                            "speedup": 1.0,
                            "candidate_faster": False,
                            "skip_reason": None,
                            "stressor_us": None
                            if stressor_us is None
                            else round(stressor_us, 4),
                            "stressor_repeat": stressor_repeat,
                        }
                        rows.append(row)
                        print(json.dumps(row), flush=True)
                        continue

                    if m not in CANDIDATE_M:
                        row = {
                            "mode": args.mode,
                            "contention": args.contention,
                            "candidate": candidate_id,
                            "provider": "skinny",
                            "waves": None,
                            "y_tile": None,
                            "k_waves": None,
                            "staging": None,
                            "pipeline": args.pipeline,
                            "grid_pct": args.grid_pct,
                            "grid_rounds": args.grid_rounds,
                            "n": n,
                            "m": m,
                            "k": k,
                            "pad_cols": args.pad_cols,
                            "weight_stride_n": base_case[1].stride(0),
                            "captured_calls": captured_calls,
                            "rounds": args.rounds,
                            "aiter_us": round(aiter_us, 4),
                            "candidate_us": None,
                            "aiter_samples_us": json.dumps(
                                [round(sample, 4) for sample in aiter_samples]
                            ),
                            "candidate_samples_us": None,
                            "speedup": None,
                            "candidate_faster": None,
                            "skip_reason": "native kernel supports M in [1,8]",
                            "stressor_us": None
                            if stressor_us is None
                            else round(stressor_us, 4),
                            "stressor_repeat": stressor_repeat,
                        }
                        rows.append(row)
                        print(json.dumps(row), flush=True)
                        continue

                    if candidate_id == "AUTO":
                        candidate = None
                    elif candidate_id == "MANUAL":
                        candidate = manual_candidate
                    else:
                        candidate = _CANDIDATE_REGISTRY[candidate_id]

                    resolved_staging = (
                        None
                        if candidate is None
                        else resolve_staging(
                            candidate, m=m, k=k, lds_capacity=lds_capacity
                        )
                    )

                    if (
                        candidate is not None
                        and candidate.waves % candidate.k_waves != 0
                    ):
                        row = {
                            "mode": args.mode,
                            "contention": args.contention,
                            "candidate": candidate_id,
                            "provider": "skinny",
                            "waves": candidate.waves,
                            "y_tile": candidate.y_tile,
                            "k_waves": candidate.k_waves,
                            "staging": resolved_staging,
                            "pipeline": args.pipeline,
                            "grid_pct": args.grid_pct,
                            "grid_rounds": args.grid_rounds,
                            "n": n,
                            "m": m,
                            "k": k,
                            "pad_cols": args.pad_cols,
                            "weight_stride_n": base_case[1].stride(0),
                            "captured_calls": captured_calls,
                            "rounds": args.rounds,
                            "aiter_us": round(aiter_us, 4),
                            "candidate_us": None,
                            "aiter_samples_us": json.dumps(
                                [round(sample, 4) for sample in aiter_samples]
                            ),
                            "candidate_samples_us": None,
                            "speedup": None,
                            "candidate_faster": None,
                            "skip_reason": (
                                f"k_waves={candidate.k_waves} does not divide "
                                f"waves={candidate.waves}"
                            ),
                            "stressor_us": None
                            if stressor_us is None
                            else round(stressor_us, 4),
                            "stressor_repeat": stressor_repeat,
                        }
                        rows.append(row)
                        print(json.dumps(row), flush=True)
                        continue

                    if candidate is not None and k // 128 < candidate.k_waves:
                        row = {
                            "mode": args.mode,
                            "contention": args.contention,
                            "candidate": candidate_id,
                            "provider": "skinny",
                            "waves": candidate.waves,
                            "y_tile": candidate.y_tile,
                            "k_waves": candidate.k_waves,
                            "staging": resolved_staging,
                            "pipeline": args.pipeline,
                            "grid_pct": args.grid_pct,
                            "grid_rounds": args.grid_rounds,
                            "n": n,
                            "m": m,
                            "k": k,
                            "pad_cols": args.pad_cols,
                            "weight_stride_n": base_case[1].stride(0),
                            "captured_calls": captured_calls,
                            "rounds": args.rounds,
                            "aiter_us": round(aiter_us, 4),
                            "candidate_us": None,
                            "aiter_samples_us": json.dumps(
                                [round(sample, 4) for sample in aiter_samples]
                            ),
                            "candidate_samples_us": None,
                            "speedup": None,
                            "candidate_faster": None,
                            "skip_reason": (
                                f"k_waves={candidate.k_waves} exceeds available "
                                f"128-wide K groups for k={k}"
                            ),
                            "stressor_us": None
                            if stressor_us is None
                            else round(stressor_us, 4),
                            "stressor_repeat": stressor_repeat,
                        }
                        rows.append(row)
                        print(json.dumps(row), flush=True)
                        continue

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
                    if candidate is not None and lds_bytes > lds_capacity:
                        row = {
                            "mode": args.mode,
                            "contention": args.contention,
                            "candidate": candidate_id,
                            "provider": "skinny",
                            "waves": candidate.waves,
                            "y_tile": candidate.y_tile,
                            "k_waves": candidate.k_waves,
                            "staging": resolved_staging,
                            "pipeline": args.pipeline,
                            "grid_pct": args.grid_pct,
                            "grid_rounds": args.grid_rounds,
                            "n": n,
                            "m": m,
                            "k": k,
                            "pad_cols": args.pad_cols,
                            "weight_stride_n": base_case[1].stride(0),
                            "captured_calls": captured_calls,
                            "rounds": args.rounds,
                            "aiter_us": round(aiter_us, 4),
                            "candidate_us": None,
                            "aiter_samples_us": json.dumps(
                                [round(sample, 4) for sample in aiter_samples]
                            ),
                            "candidate_samples_us": None,
                            "speedup": None,
                            "candidate_faster": None,
                            "skip_reason": (
                                f"total LDS footprint "
                                f"{lds_bytes} "
                                f"exceeds device limit {lds_capacity}"
                            ),
                            "stressor_us": None
                            if stressor_us is None
                            else round(stressor_us, 4),
                            "stressor_repeat": stressor_repeat,
                        }
                        rows.append(row)
                        print(json.dumps(row), flush=True)
                        continue

                    configured_launch = None
                    if candidate is not None:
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

                    skinny_fn = make_provider_call(
                        "skinny",
                        base_case,
                        cu,
                        configured_launch=configured_launch,
                    )
                    actual = skinny_fn()
                    torch.testing.assert_close(actual, reference, rtol=5e-2, atol=1e-1)
                    if args.mode == "isolated":
                        candidate_us, candidate_samples = _mean_us(
                            lambda skinny_fn=skinny_fn: bench_graph(
                                skinny_fn,
                                graph_calls=args.graph_calls,
                                replays=args.replays,
                            ),
                            args.rounds,
                        )
                    elif args.mode == "rotating":
                        assert rotating_pool is not None
                        assert aiter_calls is not None
                        skinny_calls = [
                            make_provider_call(
                                "skinny",
                                case,
                                cu,
                                configured_launch=configured_launch,
                            )
                            for case in rotating_pool
                        ]
                        torch.testing.assert_close(
                            skinny_calls[0](), aiter_calls[0](), rtol=5e-2, atol=1e-1
                        )
                        candidate_us, candidate_samples = _mean_us(
                            lambda skinny_calls=skinny_calls: bench_graph_calls(
                                skinny_calls, replays=args.replays
                            ),
                            args.rounds,
                        )
                    else:
                        assert stressor_fn is not None

                        def skinny_concurrent(
                            skinny_fn=skinny_fn, stressor_fn=stressor_fn
                        ):
                            concurrent_call(skinny_fn, stressor_fn, aux_stream)

                        candidate_us, candidate_samples = _mean_us(
                            lambda skinny_concurrent=skinny_concurrent: bench_graph(
                                skinny_concurrent,
                                graph_calls=args.graph_calls,
                                replays=args.replays,
                            ),
                            args.rounds,
                        )

                    row = {
                        "mode": args.mode,
                        "contention": args.contention,
                        "candidate": candidate_id,
                        "provider": "skinny",
                        "waves": None if candidate is None else candidate.waves,
                        "y_tile": None if candidate is None else candidate.y_tile,
                        "k_waves": None if candidate is None else candidate.k_waves,
                        "staging": resolved_staging,
                        "pipeline": args.pipeline,
                        "grid_pct": args.grid_pct,
                        "grid_rounds": args.grid_rounds,
                        "n": n,
                        "m": m,
                        "k": k,
                        "pad_cols": args.pad_cols,
                        "weight_stride_n": base_case[1].stride(0),
                        "captured_calls": captured_calls,
                        "rounds": args.rounds,
                        "aiter_us": round(aiter_us, 4),
                        "candidate_us": round(candidate_us, 4),
                        "aiter_samples_us": json.dumps(
                            [round(sample, 4) for sample in aiter_samples]
                        ),
                        "candidate_samples_us": json.dumps(
                            [round(sample, 4) for sample in candidate_samples]
                        ),
                        "speedup": round(aiter_us / candidate_us, 4),
                        "candidate_faster": candidate_us < aiter_us,
                        "skip_reason": None,
                        "stressor_us": None
                        if stressor_us is None
                        else round(stressor_us, 4),
                        "stressor_repeat": stressor_repeat,
                    }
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
