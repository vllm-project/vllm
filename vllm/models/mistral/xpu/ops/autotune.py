# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Autotuning of the Mistral XPU Triton kernels (`ops/`).

Each tuned launch site benchmarks its configs once per tuning key (shape
class and path; Triton appends the argument dtypes) and then reuses the pick.
The first config of every list is the fixed launch config of that key class,
so `VLLM_TRITON_FORCE_FIRST_CONFIG=1` (first valid config, no timing) runs the
fixed configs, and `VLLM_BATCH_INVARIANT=1` runs them without autotuning and
without tensor descriptors (`platform.use_kernel_autotune`).

First-use cost: a key that is not cached yet compiles and times every config
that survives pruning before the launch returns; the engine step that meets a
new key blocks for that long. The picks persist on disk because vLLM sets
`TRITON_CACHE_AUTOTUNING=1` (`env_override.py`); clear the Triton cache dir to
re-tune.
"""

from collections.abc import Sequence
from typing import Any

from vllm.triton_utils import triton


def autotune(configs: Sequence[Any], key: Sequence[str], **kwargs: Any):
    """`triton.autotune` over `configs`; `configs[0]` must be the fixed
    launch config of the kernel."""
    return triton.autotune(configs=list(configs), key=list(key), **kwargs)


def autotune_warps(
    fixed: int, others: Sequence[int], key: Sequence[str], **kwargs: Any
):
    """`autotune` over the warp count only: `fixed` (the kernel's fixed
    launch) first, then `others`. The key gets the kernel's `token_bucket`
    argument (`token_bucket()`): the fused eager kernels run one program per
    token (or per token and head block), so the batch size changes the
    occupancy, not the per-program work."""
    warps = [fixed, *(w for w in others if w != fixed)]
    return autotune(
        [triton.Config({}, num_warps=w) for w in warps],
        [*key, "token_bucket"],
        **kwargs,
    )


def token_bucket(num_tokens: int) -> int:
    """Tuning class of a batch: 0 for decode-sized batches, 1 above."""
    return int(num_tokens > 128)
