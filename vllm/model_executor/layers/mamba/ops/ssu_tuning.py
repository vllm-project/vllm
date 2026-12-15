# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reusable warmup autotuning helpers for Mamba selective_state_update."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import isfinite

import torch

from vllm.logger import init_logger
from vllm.triton_utils import triton

from .mamba_ssm import _get_default_ssm_launch_config, override_ssm_config
from .mamba_ssm import selective_state_update as triton_selective_state_update

logger = init_logger(__name__)

_BSM_CHOICES_ALL = [4, 8, 16, 32, 64, 128, 256]
NUM_WARPS_CHOICES = [1, 2, 4, 8]

# Alternating timings of the sweep winner and the default before keeping the
# winner.
_HEAD_TO_HEAD_ROUNDS = 2

# Speedup over the default a winner needs in the side-by-side timing, so timing
# noise does not replace the default with a config that is no faster.
_MIN_SPEEDUP = 1.02

_CUDA_MAX_GRID_DIM = 65535
_MAX_EFFECTIVE_BATCH = 262144

# Mirrors the standalone SSU benchmark's default deployment batch grid. Warmup
# clips this to the actual server request limit and adds the exact max so the
# generated cache can replace the manual benchmark for common serving shapes.
DEFAULT_REQUEST_BATCH_BUCKETS = (1, 8, 16, 32, 64, 128, 256, 512, 1024, 1536, 2048)


@dataclass(frozen=True)
class SSUTuningCase:
    batch: int
    nheads: int
    headdim: int
    dstate: int
    ngroups: int
    dtype: torch.dtype
    state_dtype: torch.dtype
    device: torch.device
    is_blackwell: bool = False

    @property
    def effective_batch(self) -> int:
        return self.batch * self.nheads


def block_size_m_choices(headdim: int) -> list[int]:
    """Return candidate BLOCK_SIZE_M values worth sweeping for headdim."""
    ceiling = 1
    while ceiling < headdim:
        ceiling <<= 1
    return [b for b in _BSM_CHOICES_ALL if b <= ceiling]


def valid_request_batches(max_num_reqs: int) -> list[int]:
    """Benchmark-style request-batch buckets clipped to the server limit."""
    if max_num_reqs <= 0:
        return []

    buckets = [b for b in DEFAULT_REQUEST_BATCH_BUCKETS if b <= max_num_reqs]
    buckets.append(max_num_reqs)
    return sorted(set(buckets))


def ssu_scratch_bytes(case: SSUTuningCase) -> int:
    """Validation holds two state copies, each including the null block."""
    state_numel = (case.batch + 1) * case.nheads * case.headdim * case.dstate
    return 2 * state_numel * case.state_dtype.itemsize


def validate_ssu_config(
    case: SSUTuningCase,
    block_size_m: int,
    num_warps: int,
    *,
    atol: float = 1e-2,
    rtol: float = 1e-2,
) -> bool:
    """Check a candidate against the default launch config on identical inputs."""
    state, out, kwargs = make_ssu_inputs(case)
    ref_state, ref_out = state.clone(), torch.empty_like(out)
    default = _get_default_ssm_launch_config(case.dstate, case.is_blackwell)
    with override_ssm_config(default):
        triton_selective_state_update(ref_state, out=ref_out, **kwargs)
    with override_ssm_config((block_size_m, num_warps)):
        triton_selective_state_update(state, out=out, **kwargs)
    return torch.allclose(out, ref_out, atol=atol, rtol=rtol) and torch.allclose(
        state, ref_state, atol=atol, rtol=rtol
    )


def make_active_cases(
    batch_sizes: list[int],
    nheads: int,
    ngroups: int,
) -> list[tuple[int, int, int]]:
    """Return sorted, deduped `(effective_batch, batch, nheads)` cases."""
    seen: dict[int, int] = {}
    for batch in batch_sizes:
        if batch <= 0 or nheads <= 0:
            continue
        if batch > _CUDA_MAX_GRID_DIM or nheads > _CUDA_MAX_GRID_DIM:
            continue
        if ngroups <= 0 or nheads % ngroups != 0:
            continue
        effective_batch = batch * nheads
        if effective_batch > _MAX_EFFECTIVE_BATCH:
            continue
        seen.setdefault(effective_batch, batch)
    return sorted((eb, batch, nheads) for eb, batch in seen.items())


def make_ssu_inputs(case: SSUTuningCase):
    """Match MambaMixer2 decode's indexed state and tied head dimensions."""
    batch, heads, dim = case.batch, case.nheads, case.headdim
    device, dtype = case.device, case.dtype
    # Block zero is padding. The indexed kernel uses 64-bit state offsets.
    state = torch.randn(
        batch + 1, heads, dim, case.dstate, dtype=case.state_dtype, device=device
    )
    group_dim = case.ngroups * case.dstate
    xbc = torch.randn(batch, heads * dim + 2 * group_dim, dtype=dtype, device=device)
    x, B, C = xbc.split((heads * dim, group_dim, group_dim), dim=-1)
    x = x.view(batch, heads, dim)
    dt = torch.randn(batch, heads, 1, dtype=dtype, device=device)
    A = -torch.rand(heads, 1, 1, dtype=torch.float32, device=device)
    D = torch.randn(heads, 1, dtype=dtype, device=device)
    kwargs = dict(
        x=x,
        dt=dt.expand_as(x),
        A=A.expand(-1, dim, case.dstate),
        B=B.view(batch, case.ngroups, case.dstate),
        C=C.view(batch, case.ngroups, case.dstate),
        D=D.expand(-1, dim),
        dt_bias=torch.randn_like(D).expand(-1, dim),
        dt_softplus=True,
        state_batch_indices=torch.arange(
            1, batch + 1, dtype=torch.int32, device=device
        ),
        is_blackwell=case.is_blackwell,
    )
    return state, torch.empty_like(x), kwargs


def benchmark_ssu_config(
    case: SSUTuningCase,
    block_size_m: int,
    num_warps: int,
    *,
    num_iters: int = 100,
    num_warmup: int = 20,
    graph_batch_size: int = 10,
) -> float | None:
    """Benchmark one config on disposable buffers and return microseconds.

    Timing matches benchmarks/kernels/benchmark_selective_state_update.py, which
    produced the bundled config tables.
    """
    try:
        state, out, kwargs = make_ssu_inputs(case)

        with override_ssm_config((block_size_m, num_warps)):
            for _ in range(num_warmup):
                triton_selective_state_update(state, out=out, **kwargs)
            torch.accelerator.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(graph_batch_size):
                    triton_selective_state_update(state, out=out, **kwargs)
            torch.accelerator.synchronize()

            for _ in range(5):
                graph.replay()
            torch.accelerator.synchronize()

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            latencies: list[float] = []
            for _ in range(num_iters):
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                latencies.append(start.elapsed_time(end))
            graph.reset()
        return sum(latencies) / (num_iters * graph_batch_size) * 1000
    except Exception as e:
        if not isinstance(e, triton.OutOfResources):
            logger.warning_once(
                "Mamba SSU tuning: a candidate config failed with %s. Further "
                "failures are logged at debug level.",
                type(e).__name__,
            )
        logger.debug(
            "SSU config M=%d,w=%d failed for %s: %s",
            block_size_m,
            num_warps,
            case,
            e,
        )
        return None


def tune_ssu_case(
    case: SSUTuningCase, *, num_iters: int = 100, num_warmup: int = 20
) -> dict[str, int] | None:
    """Return the fastest candidate that reproduces the default config's output,
    or the default unless that candidate beats it by `_MIN_SPEEDUP`."""

    def time_config(config: tuple[int, int]) -> float | None:
        elapsed = benchmark_ssu_config(
            case, *config, num_iters=num_iters, num_warmup=num_warmup
        )
        return elapsed if elapsed and elapsed > 0 and isfinite(elapsed) else None

    timings = []
    for config in product(block_size_m_choices(case.headdim), NUM_WARPS_CHOICES):
        elapsed_us = time_config(config)
        if elapsed_us is not None:
            timings.append((elapsed_us, config))
    for elapsed_us, config in sorted(timings):
        if validate_ssu_config(case, *config):
            winner_us, winner = elapsed_us, config
            break
    else:
        return None

    default = _get_default_ssm_launch_config(case.dstate, case.is_blackwell)
    default_us = winner_us
    if winner != default:
        pairs = []
        for _ in range(_HEAD_TO_HEAD_ROUNDS):
            baseline, candidate = time_config(default), time_config(winner)
            if baseline is not None and candidate is not None:
                pairs.append((baseline, candidate))
        if not pairs:
            logger.warning_once("SSU timing comparison failed; keeping the default.")
            return {"BLOCK_SIZE_M": default[0], "num_warps": default[1]}
        default_us = min(b for b, _ in pairs)
        winner_us = min(c for _, c in pairs)
        if default_us < winner_us * _MIN_SPEEDUP:
            winner, winner_us = default, default_us

    logger.info(
        "Mamba SSU tuned effective_batch=%d to BLOCK_SIZE_M=%d num_warps=%d "
        "(%.2f us, default %.2f us).",
        case.effective_batch,
        *winner,
        winner_us,
        default_us,
    )
    return {"BLOCK_SIZE_M": winner[0], "num_warps": winner[1]}
