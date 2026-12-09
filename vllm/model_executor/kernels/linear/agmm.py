# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Fused all-gather + GEMM (AGMM) kernels for ColumnParallelLinear.

At a sequence-parallel boundary a column-parallel projection gathers the
token shards before its GEMM. An AGMM kernel fuses the two; the layer falls
back to a plain all-gather followed by the QuantMethod GEMM whenever no
kernel is selected or `should_run` declines a particular forward.
"""

from functools import lru_cache
from typing import TYPE_CHECKING

import torch

from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group
from vllm.model_executor.kernels.linear.collective import (
    CollectiveLinearFactory,
    CollectiveLinearKernel,
)
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.model_executor.layers.linear import ColumnParallelLinear


# Below this many tokens per rank the pipelined copy-engine all-gather costs
# more than it hides behind the GEMM (B300 TP4, K=8192).
FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK = 1024


@lru_cache
def has_fused_all_gather_matmul() -> bool:
    try:
        import torch.distributed._symmetric_memory  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch.ops.symm_mem, "fused_all_gather_matmul")


def can_sp_all_gather_matmul(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether `sp_all_gather_matmul` applies to this shard and weight."""
    return (
        x.shape[0] >= FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK
        and x.dtype == weight.dtype == torch.bfloat16
        and weight.ndim == 2
        and not torch.cuda.is_current_stream_capturing()
        and has_fused_all_gather_matmul()
    )


def sp_all_gather_matmul(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """`all_gather(x) @ weight.T` over the TP group, overlapping the gather
    with the GEMM."""
    _, outputs = torch.ops.symm_mem.fused_all_gather_matmul(
        x.contiguous(),
        [weight.t()],
        gather_dim=0,
        group_name=get_tp_group().device_group.group_name,
    )
    return outputs[0]


class AGMMKernel(CollectiveLinearKernel):
    """Fused all-gather + GEMM for a sequence-parallel ColumnParallelLinear.

    `__call__` receives the token-sharded input and returns the gathered
    projection `[num_tokens, output_size_per_partition]` without bias; the
    layer adds the bias itself when needed.
    """


class SymmMemAGMMKernel(AGMMKernel):
    """Generic backend on torch symmetric memory (`fused_all_gather_matmul`).

    Supports unquantized BF16 layers only; quantized layers keep the unfused
    path so their QuantMethod GEMM semantics are preserved.

    Optional token window on top of the backend's own threshold, in per-rank
    shard rows (the kernel's input is the sequence shard). Models that
    measured a different break-even point register a subclass with the
    window baked in, mirroring the MMRS windowed subclasses.
    """

    min_tokens: int | None = None
    max_tokens: int | None = None

    def __init__(
        self, min_tokens: int | None = None, max_tokens: int | None = None
    ) -> None:
        """Optional per-rank token window on top of the backend default."""
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens

    @classmethod
    def can_implement(
        cls, layer: "ColumnParallelLinear", vllm_config: "VllmConfig"
    ) -> bool:
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod

        weight = getattr(layer, "weight", None)
        return (
            current_platform.is_cuda()
            and has_fused_all_gather_matmul()
            and isinstance(layer.quant_method, UnquantizedLinearMethod)
            and weight is not None
            and weight.ndim == 2
            and weight.dtype == torch.bfloat16
        )

    def should_run(
        self, x: torch.Tensor, forward_context: "ForwardContext | None"
    ) -> bool:
        min_tokens = (
            self.min_tokens
            if self.min_tokens is not None
            else FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK
        )
        if (
            not isinstance(x, torch.Tensor)
            or x.ndim != 2
            or x.dtype != torch.bfloat16
            or x.shape[0] < min_tokens
            or (self.max_tokens is not None and x.shape[0] > self.max_tokens)
            or torch.cuda.is_current_stream_capturing()
        ):
            return False
        # The input may already be gathered (GDN gathers once, shared by its
        # QKVZ and BA projections); never gather twice. The gathered width is
        # either num_tokens or num_tokens padded up to a TP multiple.
        if (
            forward_context is not None
            and (batch_descriptor := forward_context.batch_descriptor) is not None
        ):
            num_tokens = batch_descriptor.num_tokens
            tp_size = get_tensor_model_parallel_world_size()
            padded = num_tokens + (-num_tokens) % tp_size
            return x.shape[0] not in (num_tokens, padded)
        return True

    def __call__(self, x: torch.Tensor, layer: "ColumnParallelLinear") -> torch.Tensor:
        return sp_all_gather_matmul(x, layer.weight)


class AGMMFactory(CollectiveLinearFactory):
    """The factory selecting an AGMM kernel for one ColumnParallelLinear.

    Models opt a layer into fused all-gather + GEMM by passing
    `fused_gemm_comms=True` to the layer; the layer binds the kernel this
    factory selects: built-in backends are registered as generic, and a
    model needing its own kernel registers it here for its model type.
    """

    @classmethod
    def create(
        cls, layer: "ColumnParallelLinear", vllm_config: "VllmConfig"
    ) -> "AGMMKernel | None":
        """Create the kernel for `layer`, or None to keep the unfused path."""
        kernel = super().create(layer, vllm_config)
        assert kernel is None or isinstance(kernel, AGMMKernel)
        return kernel

    @classmethod
    def _register_defaults(cls) -> None:
        cls.register(SymmMemAGMMKernel)
