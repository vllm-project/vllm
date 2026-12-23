# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import functools


@functools.cache
def use_sm100_kernels() -> bool:
    """Whether to run the Blackwell kernels (tml_fa4, tcgen05 attention,
    TRT-LLM-gen expert GEMMs, e2m1 conversions). Hopper uses Humming experts;
    SM12x uses Triton experts and does not support tcgen05."""
    from vllm.platforms import current_platform

    return current_platform.is_device_capability_family(100)


def eager_token_counts(vllm_config) -> range:
    """Token counts of the batches that run at their exact size: those above
    the largest captured prefill size, or all without prefill CUDA graphs."""
    from vllm.config import CUDAGraphMode

    compilation_config = vllm_config.compilation_config
    first = 1
    if compilation_config.cudagraph_mode.mixed_mode() != CUDAGraphMode.NONE:
        first += max(compilation_config.prefill_cudagraph_capture_token_sizes or [0])
    return range(first, vllm_config.scheduler_config.max_num_batched_tokens + 1)
