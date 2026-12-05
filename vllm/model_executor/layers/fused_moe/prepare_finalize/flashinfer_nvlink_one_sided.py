# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.distributed import get_ep_group
from vllm.distributed.device_communicators.all2all import (
    FlashInferNVLinkOneSidedManager,
)
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import (
    moe_kernel_quantize_input,
    restore_dispatched_scale_layout,
)

if TYPE_CHECKING:
    from flashinfer.fused_moe import QuantFormat


def get_local_sizes() -> list[int] | None:
    dp_metadata = get_forward_context().dp_metadata
    if dp_metadata is None:  # PCP with DP=1
        return None
    return dp_metadata.get_chunk_sizes_across_dp_rank()


def _fast_transport_max_tokens(communication: object) -> int:
    """Return the token limit of FlashInfer's zero-fence (sentinel / Lamport)
    transport, or 0 when every step uses the fence transport."""
    sentinel_max = getattr(communication, "sentinel_max_tokens", 0)
    if sentinel_max:
        return int(sentinel_max)
    if getattr(communication, "lamport_enabled", False):
        return int(getattr(communication, "lamport_max_tokens", 0))
    return 0


class FlashInferNVLinkOneSidedPrepareAndFinalize(mk.FusedMoEPrepareAndFinalizeModular):
    """FlashInfer implementation using the MoE EP communication wrapper."""

    all2all_manager: FlashInferNVLinkOneSidedManager

    def __init__(
        self,
        max_num_tokens: int,
        top_k: int,
        num_experts: int,
        hidden_size: int,
        dispatch_format: "QuantFormat | None" = None,
        extra_payload_bytes_per_token: int = 0,
        num_dispatchers: int = 1,
    ):
        super().__init__()
        self.max_num_tokens = max_num_tokens
        self.top_k = top_k
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.num_dispatchers_ = num_dispatchers

        device_communicator = get_ep_group().device_communicator
        assert device_communicator is not None
        all2all_manager = device_communicator.all2all_manager
        assert isinstance(all2all_manager, FlashInferNVLinkOneSidedManager)
        self.all2all_manager = all2all_manager
        self.all2all_manager.initialize(
            max_num_tokens=self.max_num_tokens,
            top_k=self.top_k,
            num_experts=self.num_experts,
            hidden_size=self.hidden_size,
            dispatch_format=dispatch_format,
            extra_payload_bytes_per_token=extra_payload_bytes_per_token,
        )

    @property
    def activation_format(self) -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    def max_num_tokens_per_rank(self) -> int | None:
        return None

    def num_dispatchers(self) -> int:
        return self.num_dispatchers_

    def output_is_reduced(self) -> bool:
        return True

    def topk_indices_dtype(self) -> torch.dtype | None:
        return torch.int32

    def allocate_fused_expert_output(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> torch.Tensor | None:
        # Combine reads one reduced row per received token straight from the
        # workspace, which is sized for 16-bit rows.
        if not isinstance(weight_and_reduce_impl, TopKWeightAndReduceNoOP):
            return None
        if dtype not in (torch.bfloat16, torch.float16):
            return None
        communication = self.all2all_manager.get_communication()
        buffer = communication.get_combine_input_buffer(dtype)
        if tuple(buffer.shape) != tuple(shape) or buffer.device != device:
            return None
        return buffer

    def prepare(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool = False,
    ) -> mk.PrepareResultType:
        if apply_router_weight_on_input:
            topk = topk_ids.size(1)
            assert topk == 1, (
                "apply_router_weight_on_input is only implemented for topk=1"
            )
            a1.mul_(topk_weights.to(a1.dtype))

        global_num_tokens_cpu = get_local_sizes()
        self.runtime_max_tokens_per_rank = (
            max(global_num_tokens_cpu)
            if global_num_tokens_cpu is not None
            else a1.shape[0]
        )

        if defer_input_quant:
            dispatch_x, dispatch_x_sf = a1, None
        else:
            dispatch_x, dispatch_x_sf = moe_kernel_quantize_input(
                a1,
                quant_config.a1_gscale,
                quant_config.quant_dtype,
                quant_config.per_act_token_quant,
                quant_config.block_shape,
                is_scale_swizzled=False,  # delay swizzle to after comm
                mx_alignment=quant_config.mx_alignment,
            )

        communication = self.all2all_manager.get_communication()
        # FlashInfer's sentinel/Lamport transport requires 4-byte topk_weights
        # (float32); narrower weights (e.g. bfloat16/float16) silently fall
        # back to the fence transport + moe_a2a_sanitize_expert_ids kernel.
        dispatch_topk_weights = topk_weights
        fast_max_tokens = _fast_transport_max_tokens(communication)
        if (
            fast_max_tokens > 0
            and self.runtime_max_tokens_per_rank <= fast_max_tokens
            and dispatch_topk_weights.element_size() != 4
        ):
            dispatch_topk_weights = dispatch_topk_weights.to(torch.float32)
        received = communication.dispatch(
            dispatch_x,
            topk_ids,
            dispatch_topk_weights,
            hidden_states_scale=dispatch_x_sf,
            runtime_max_tokens_per_rank=self.runtime_max_tokens_per_rank,
        )
        recv_x_sf = received.hidden_states_scale
        if recv_x_sf is not None:
            x_sf_width = recv_x_sf.shape[-1]
            # Swizzle after the A2A if the MoE kernel expects swizzled scales.
            recv_x_sf = restore_dispatched_scale_layout(
                recv_x_sf.view(-1, x_sf_width),
                quant_config.quant_dtype,
                quant_config.is_scale_swizzled,
            )
            assert recv_x_sf is not None
            recv_x_sf = recv_x_sf.view(-1, x_sf_width)
        return (
            received.hidden_states,
            recv_x_sf,
            None,
            received.topk_ids,
            received.topk_weights,
        )

    def finalize(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> None:
        communication = self.all2all_manager.get_communication()
        communication.combine(
            fused_expert_output,
            output=output,
        )
