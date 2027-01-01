# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, NamedTuple

import vllm.envs as envs
from vllm.config.compilation import CompilationConfig, CompilationMode, CUDAGraphMode
from vllm.config.utils import Range

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

_SIZE_FIELDS = frozenset({"num_tokens", "num_reqs"})


class WarmupRegime(NamedTuple):
    """Capture regime shared across batch sizes.

    Warm-up dedup assumes kernels outside `torch.compile` specialize only on
    the fields held here.
    """

    desc_type: type[BatchExecutionDescriptor]
    attrs: tuple[tuple[str, Hashable], ...]
    one_token_per_req: bool
    compile_range: Range | None


def _warmup_regime(
    desc: BatchExecutionDescriptor,
    compilation_config: CompilationConfig,
    max_num_reqs: int,
    compile_ranges: Sequence[Range],
) -> WarmupRegime | None:
    """Return a shared regime key, or None to warm `desc` individually."""
    if (
        desc.cg_mode == CUDAGraphMode.FULL
        and desc.uniform_token_count is None
        and desc.max_query_len is None
    ):
        # Unbounded mixed FULL graphs use num_tokens as max_query_len.
        return None
    compile_range: Range | None = None
    if compilation_config.mode == CompilationMode.VLLM_COMPILE:
        # DBO compiles each slice at its own token count.
        if desc.num_ubatches > 1:
            return None
        compile_range = compilation_config.find_compile_range(
            desc.num_tokens, compile_ranges
        )
    elif compilation_config.mode != CompilationMode.NONE:
        # Other compilers own their shape specializations.
        return None

    return WarmupRegime(
        desc_type=type(desc),
        attrs=tuple(
            (f.name, getattr(desc, f.name))
            for f in fields(desc)
            if f.name not in _SIZE_FIELDS
        ),
        one_token_per_req=desc.num_tokens == desc.dummy_num_reqs(max_num_reqs),
        compile_range=compile_range,
    )


def descs_to_warm(
    descs: Sequence[BatchExecutionDescriptor],
    compilation_config: CompilationConfig,
    max_num_reqs: int,
) -> set[BatchExecutionDescriptor]:
    """Select the descriptors in `descs` that run an eager capture warm-up.

    Expects `descs` in capture order (widest first) so the first descriptor
    seen in each regime is the largest one.
    """
    if not envs.VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME:
        return set(descs)
    compile_ranges = compilation_config.get_compile_ranges()
    seen: set[WarmupRegime] = set()
    to_warm: set[BatchExecutionDescriptor] = set()
    for desc in descs:
        regime = _warmup_regime(desc, compilation_config, max_num_reqs, compile_ranges)
        if regime is None or regime not in seen:
            if regime is not None:
                seen.add(regime)
            to_warm.add(desc)
    return to_warm


@dataclass(frozen=True, slots=True)
class ForwardTimings:
    """Host submission time and observed replay span, both in milliseconds."""

    num_tokens: int
    eager_host_ms: float
    piecewise_device_ms: float


def piecewise_cutoff(timings: Sequence[ForwardTimings]) -> float | None:
    """Find the last crossing, extrapolating only below the sampled range."""
    points = sorted(timings, key=lambda t: t.num_tokens)
    gaps = [t.eager_host_ms - 1.05 * t.piecewise_device_ms for t in points]
    if gaps[-1] > 0:
        return None
    # If all samples fit, extend the lowest segment to the left only
    # when the gap decreases with increasing width.
    i = 1 if gaps[1] > 0 else 0
    left, right = points[i].num_tokens, points[i + 1].num_tokens
    if gaps[i] <= gaps[i + 1]:
        return left
    return left + (right - left) * (gaps[i] / (gaps[i] - gaps[i + 1]))
