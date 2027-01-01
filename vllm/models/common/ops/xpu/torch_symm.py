# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from functools import lru_cache

import torch

from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import LinearBase
from vllm.models.common.ops.sequence_parallel import sp_all_gather_matmul

from .collective_gemm import linear_bias

logger = init_logger(__name__)

# Measured on B60 TP4, Qwen3.5-27B (CI runs on B70): the fused all-gather wins
# from 512 tokens per rank.
MIN_TOKENS_PER_RANK = 512

# Measured on B60: writing each W8A8 shard with `_scaled_mm.out` saves the output
# copy only when shard_tokens * N is at least this; below it the op's fixed
# overhead outweighs the saving.
SCALED_MM_OUT_MIN_ELEMENTS = 1 << 22


@lru_cache
def can_use_symm_mem() -> bool:
    """Whether symmetric memory can import peer allocations. It uses
    `pidfd_getfd`, which container seccomp profiles block without
    CAP_SYS_PTRACE."""
    from torch.distributed import _symmetric_memory as symm

    from vllm.distributed import get_tp_group

    tp_group = get_tp_group()
    if tp_group.world_size < 2:
        return False
    reason = "a peer rank failed"
    try:
        tensor = symm.empty(1 << 10, dtype=torch.bfloat16, device=tp_group.device)
        symm.rendezvous(tensor, tp_group.device_group.group_name)
        ok = 1
    except RuntimeError as e:
        reason, ok = str(e), 0
    # Every rank must take the same path: the fused ops are collective.
    flag = torch.tensor([ok], device="cpu")
    torch.distributed.all_reduce(
        flag, op=torch.distributed.ReduceOp.MIN, group=tp_group.cpu_group
    )
    if flag.item():
        return True

    logger.warning_once(
        "Symmetric memory cannot import peer allocations (%s); falling back to "
        "unfused all-gather GEMMs for sequence parallelism, which may degrade "
        "performance. In a container this is usually the seccomp profile "
        "blocking pidfd_getfd: start it with --cap-add=SYS_PTRACE (or "
        "--security-opt seccomp=unconfined).",
        reason,
    )
    return False


@lru_cache
def has_fused_all_gather_matmul() -> bool:
    try:
        import torch.distributed._symmetric_memory  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch.ops.symm_mem, "fused_all_gather_matmul") and can_use_symm_mem()


@lru_cache
def has_pipelined_all_gather() -> bool:
    try:
        from torch.distributed._symmetric_memory import (  # noqa: F401
            _pipelined_multi_all_gather_and_consume,
        )
    except ImportError:
        return False
    return can_use_symm_mem()


def bf16_all_gather_gemm(
    linear: LinearBase, x: torch.Tensor, num_tokens: int
) -> torch.Tensor:
    out = sp_all_gather_matmul(x, linear.weight)[:num_tokens]
    bias = linear_bias(linear)
    return out + bias if bias is not None else out


def pipelined_all_gather_gemm(
    inputs: list[torch.Tensor],
    output: torch.Tensor,
    consume: Callable[[list[torch.Tensor], int], None],
) -> None:
    from torch.distributed._symmetric_memory import (
        _pipelined_multi_all_gather_and_consume,
    )

    gathered_tokens = output.shape[0]
    _pipelined_multi_all_gather_and_consume(
        inputs,
        consume,
        [t.new_empty(gathered_tokens, t.shape[1]) for t in inputs],
        get_tp_group().device_group.group_name,
        False,
    )
