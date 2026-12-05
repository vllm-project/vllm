# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MoE experts that dispatch and combine themselves.

Such a megakernel routes on vLLM's top-k output and then dispatches the
unquantized tokens to the expert ranks, runs the experts and combines the
weighted outputs, so it is paired with a pass-through prepare/finalize.
"""

from abc import abstractmethod

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey


class SelfDispatchingExperts(mk.FusedMoEExpertsModular):
    """Experts of a megakernel that dispatches and combines itself.

    Subclasses name the device, quantization and activation they support and
    the remaining layer features they lack (`_unsupported_reasons`).
    """

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        supported, reason = mk.FusedMoEExperts.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )
        if not supported:
            return False, reason
        assert issubclass(cls, SelfDispatchingExperts)
        reasons = cls._unsupported_reasons(moe_config, weight_key, activation_key)
        if reasons:
            return False, f"kernel does not support {', '.join(reasons)}"
        return True, None

    @staticmethod
    @abstractmethod
    def _unsupported_reasons(
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> tuple[str, ...]:
        """Features of the layer or deployment the megakernel lacks beyond the
        framework's checks."""
        raise NotImplementedError

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return moe_parallel_config.use_ep

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        return (0,), (0,), (M, K)


def max_num_tokens_across_dp() -> int | None:
    """The largest token count of the current step over the DP ranks, if the
    forward context has it.

    Dispatch and combine are collective, so every EP rank must take its
    size-dependent choices (kernel variants, workspaces) from this count.
    """
    if not is_forward_context_available():
        return None
    dp_metadata = get_forward_context().dp_metadata
    if dp_metadata is None:
        return None
    return int(dp_metadata.num_tokens_across_dp_cpu.max())


def warmup_inputs(
    hidden_size: int,
    num_experts: int,
    top_k: int,
    device: torch.device,
    topk_ids_dtype: torch.dtype = torch.int32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hidden states, top-k ids and weights of a collective warmup call: one
    zero bf16 token routed with equal weights to `top_k` experts spread over
    the EP ranks."""
    hidden_states = torch.zeros(1, hidden_size, dtype=torch.bfloat16, device=device)
    topk_ids = (
        torch.arange(top_k, dtype=topk_ids_dtype, device=device)
        .mul_(num_experts // top_k)
        .view(1, top_k)
    )
    topk_weights = torch.full(
        (1, top_k), 1.0 / top_k, dtype=torch.float32, device=device
    )
    return hidden_states, topk_ids, topk_weights
