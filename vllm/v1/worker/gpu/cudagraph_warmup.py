# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import fields
from typing import TYPE_CHECKING, NamedTuple

import vllm.envs as envs
from vllm.config.compilation import CompilationConfig, CompilationMode, CUDAGraphMode
from vllm.config.utils import Range
from vllm.config.vllm import _QWEN3_5_ARCHITECTURES, VllmConfig
from vllm.logger import init_logger
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

logger = init_logger(__name__)

_SIZE_FIELDS = frozenset({"num_tokens", "num_reqs"})

_WARM_ONCE_ARCHITECTURES = _QWEN3_5_ARCHITECTURES | {
    "MiniMaxM3SparseForCausalLM",
    "MiniMaxM3SparseForConditionalGeneration",
}


def _warm_once_per_regime(vllm_config: VllmConfig) -> bool:
    """On by default for the models above on B200 and B300, with the default attention,
    MoE and linear backends, tensor parallelism only and no drafter."""
    if envs.is_set("VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME"):
        return envs.VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME
    model_config = vllm_config.model_config
    attention_config = vllm_config.attention_config
    kernel_config = vllm_config.kernel_config
    parallel_config = vllm_config.parallel_config
    enabled = (
        not _WARM_ONCE_ARCHITECTURES.isdisjoint(model_config.architectures)
        # Static FP8 can be tuned to cuDNN, which can't build a plan during capture.
        and model_config.quantization in (None, "fp8", "mxfp8")
        and getattr(vllm_config.quant_config, "activation_scheme", None) != "static"
        and current_platform.is_cuda()
        and any(map(current_platform.is_device_capability, (100, 103)))
        and vllm_config.compilation_config.mode == CompilationMode.NONE
        and attention_config.backend is None
        and not attention_config.backend_per_kind
        and attention_config.minimax_m3_msa_decode_backend == "cutlass"
        and kernel_config.moe_backend == "auto"
        and kernel_config.linear_backend == "auto"
        and not kernel_config.linear_backend_per_quant
        and not kernel_config.monokernel
        and not envs.VLLM_BATCH_INVARIANT
        and parallel_config.world_size_across_dp == parallel_config.tensor_parallel_size
        and parallel_config.decode_context_parallel_size == 1
        and not parallel_config.enable_expert_parallel
        and not parallel_config.use_ubatching
        and vllm_config.speculative_config is None
    )
    if enabled:
        logger.info_once(
            "Auto-enabling VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME=1. "
            "Set VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME=0 to opt out."
        )
    return enabled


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
    vllm_config: VllmConfig,
    max_num_reqs: int,
) -> set[BatchExecutionDescriptor]:
    """Select the descriptors in `descs` that run an eager capture warm-up.

    Expects `descs` in capture order (widest first) so the first descriptor
    seen in each regime is the largest one.
    """
    if not _warm_once_per_regime(vllm_config):
        return set(descs)
    compilation_config = vllm_config.compilation_config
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
